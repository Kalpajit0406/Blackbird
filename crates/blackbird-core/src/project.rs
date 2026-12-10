use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scene::{CaseScene, CURRENT_SCHEMA_VERSION};

pub const PROJECT_SCHEMA_VERSION: &str = "0.1.0";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UiState {
    #[serde(default = "default_azimuth")]
    pub camera_azimuth_deg: f64,
    #[serde(default = "default_elevation")]
    pub camera_elevation_deg: f64,
    #[serde(default = "default_distance")]
    pub camera_distance: f64,
    #[serde(default = "default_colormap")]
    pub colormap: String,
    #[serde(default)]
    pub clip_enabled: bool,
    #[serde(default)]
    pub clip_plane: f64,
    #[serde(default = "default_live_mode")]
    pub live_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectSettings {
    #[serde(default = "default_units")]
    pub units: String,
    #[serde(default = "default_colormap")]
    pub default_colormap: String,
    #[serde(default = "default_log_verbosity")]
    pub log_verbosity: String,
    /// Selected verify groups by name (`VerifyGroup::name`); empty means
    /// all groups. Stored by the Tests window (F3).
    #[serde(default)]
    pub test_groups: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectRunRef {
    pub run_id: String,
    pub scene_hash: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Project {
    pub schema_version: String,
    #[serde(default)]
    pub project_name: String,
    pub scene: CaseScene,
    #[serde(default)]
    pub ui_state: UiState,
    #[serde(default)]
    pub settings: ProjectSettings,
    #[serde(default)]
    pub runs: Vec<ProjectRunRef>,
}

#[derive(Debug, Clone)]
pub struct ProjectLoadReport {
    pub project: Project,
    pub missing_runs: Vec<String>,
}

#[derive(Debug, Error)]
pub enum ProjectError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported project schema_version '{0}' (supported '0.1.0')")]
    UnknownSchemaVersion(String),
    #[error("missing schema_version field")]
    MissingSchemaVersion,
    #[error("project_name must not be empty")]
    EmptyProjectName,
    #[error("scene fails preflight: {code}: {message}")]
    PreflightBlocked { code: String, message: String },
    #[error("run path '{0}' escapes the project folder")]
    RunPathEscapes(String),
    #[error("unsupported scene schema_version '{0}' (supported '0.1.0')")]
    UnknownSceneVersion(String),
    #[error("scene error: {0}")]
    Scene(#[from] crate::scene::SceneError),
}

fn default_azimuth() -> f64 {
    45.0
}

fn default_elevation() -> f64 {
    20.0
}

fn default_distance() -> f64 {
    10.0
}

fn default_colormap() -> String {
    "viridis".to_string()
}

fn default_live_mode() -> String {
    "none".to_string()
}

fn default_units() -> String {
    "si".to_string()
}

fn default_log_verbosity() -> String {
    "info".to_string()
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            camera_azimuth_deg: default_azimuth(),
            camera_elevation_deg: default_elevation(),
            camera_distance: default_distance(),
            colormap: default_colormap(),
            clip_enabled: false,
            clip_plane: 0.0,
            live_mode: default_live_mode(),
        }
    }
}

impl Default for ProjectSettings {
    fn default() -> Self {
        Self {
            units: default_units(),
            default_colormap: default_colormap(),
            log_verbosity: default_log_verbosity(),
            test_groups: Vec::new(),
        }
    }
}

impl Project {
    pub fn new(project_name: &str, scene: CaseScene) -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION.to_string(),
            project_name: project_name.to_string(),
            scene,
            ui_state: UiState::default(),
            settings: ProjectSettings::default(),
            runs: Vec::new(),
        }
    }

    pub fn scene_hash(&self) -> Result<String, ProjectError> {
        Ok(self.scene.canonical_hash()?)
    }

    pub fn save(&self, path: &Path) -> Result<(), ProjectError> {
        if self.project_name.trim().is_empty() {
            return Err(ProjectError::EmptyProjectName);
        }
        let parent_dir = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        std::fs::create_dir_all(&parent_dir)?;
        std::fs::create_dir_all(parent_dir.join("runs"))?;
        let contents = serde_json::to_string_pretty(self)?;
        std::fs::write(path, contents)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<ProjectLoadReport, ProjectError> {
        let contents = std::fs::read_to_string(path)?;
        let value: serde_json::Value = serde_json::from_str(&contents)?;
        let version_value = value
            .get("schema_version")
            .ok_or(ProjectError::MissingSchemaVersion)?;
        let version = match version_value.as_str() {
            Some(version) => version.to_string(),
            None => version_value.to_string(),
        };
        if version != PROJECT_SCHEMA_VERSION {
            return Err(ProjectError::UnknownSchemaVersion(version));
        }
        let mut project: Project = serde_json::from_value(value)?;
        if project.project_name.trim().is_empty() {
            return Err(ProjectError::EmptyProjectName);
        }
        if project.scene.schema_version == "0.0.1" {
            project.scene.schema_version = CURRENT_SCHEMA_VERSION.to_string();
        } else if project.scene.schema_version != CURRENT_SCHEMA_VERSION {
            return Err(ProjectError::UnknownSceneVersion(
                project.scene.schema_version.clone(),
            ));
        }
        let preflight_report = crate::preflight::preflight(&project.scene);
        if !preflight_report.ok {
            let (code, message) = match preflight_report.blockers.first() {
                Some(issue) => (issue.code.clone(), issue.message.clone()),
                None => (
                    "preflight_failed".to_string(),
                    preflight_report.summary.clone(),
                ),
            };
            return Err(ProjectError::PreflightBlocked { code, message });
        }
        let base_dir = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let mut missing_runs = Vec::new();
        for run in &project.runs {
            let run_path = Path::new(run.path.as_str());
            if run_path.is_absolute()
                || run_path
                    .components()
                    .any(|component| matches!(component, Component::ParentDir))
            {
                return Err(ProjectError::RunPathEscapes(run.path.clone()));
            }
            let resolved_path = base_dir.join(run_path);
            if !resolved_path.exists() {
                missing_runs.push(run.path.clone());
            }
        }
        Ok(ProjectLoadReport {
            project,
            missing_runs,
        })
    }

    pub fn summary(&self, missing_runs: &[String]) -> Result<serde_json::Value, ProjectError> {
        Ok(serde_json::json!({
            "project_name": self.project_name,
            "schema_version": self.schema_version,
            "scene_hash": self.scene_hash()?,
            "scene_name": self.scene.case_name,
            "run_count": self.runs.len(),
            "missing_runs": missing_runs,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp)]
    fn round_trip_first_flight_scene() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "round_trip_first_flight_scene"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let expected_hash = scene.canonical_hash().expect("scene hash");
        let mut project = Project::new("first-flight", scene);
        project.ui_state.camera_azimuth_deg = 120.0;
        project.ui_state.camera_elevation_deg = 15.0;
        project.ui_state.camera_distance = 7.5;
        project.ui_state.colormap = "turbo".to_string();
        project.ui_state.clip_enabled = true;
        project.ui_state.clip_plane = 0.25;
        project.ui_state.live_mode = "cylinder".to_string();
        project.settings.units = "imperial".to_string();
        project.settings.default_colormap = "turbo".to_string();
        project.settings.log_verbosity = "debug".to_string();

        let path = dir.join("project.blackbird.json");
        project.save(&path).expect("save project");

        let loaded = Project::load(&path).expect("load project");
        assert_eq!(
            loaded.project.scene_hash().expect("loaded scene hash"),
            expected_hash
        );
        assert_eq!(
            loaded.project.scene_hash().expect("loaded scene hash"),
            project.scene_hash().expect("project scene hash")
        );
        assert_eq!(loaded.project.ui_state.camera_azimuth_deg, 120.0);
        assert_eq!(loaded.project.ui_state.camera_elevation_deg, 15.0);
        assert_eq!(loaded.project.ui_state.camera_distance, 7.5);
        assert_eq!(loaded.project.ui_state.colormap, "turbo");
        assert!(loaded.project.ui_state.clip_enabled);
        assert_eq!(loaded.project.ui_state.clip_plane, 0.25);
        assert_eq!(loaded.project.ui_state.live_mode, "cylinder");
        assert_eq!(loaded.project.settings.units, "imperial");
        assert_eq!(loaded.project.settings.default_colormap, "turbo");
        assert_eq!(loaded.project.settings.log_verbosity, "debug");

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn test_groups_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "test_groups_round_trip"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let mut project = Project::new("first-flight", scene);
        project.settings.test_groups = vec!["canonical".to_string(), "demo".to_string()];

        let path = dir.join("project.blackbird.json");
        project.save(&path).expect("save project");

        let loaded = Project::load(&path).expect("load project");
        assert_eq!(
            loaded.project.settings.test_groups,
            vec!["canonical".to_string(), "demo".to_string()]
        );

        // Default is empty (all groups).
        assert_eq!(ProjectSettings::default().test_groups, Vec::<String>::new());

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn save_rejects_empty_project_name() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "save_rejects_empty_project_name"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let project = Project::new("   ", scene);
        let path = dir.join("project.blackbird.json");
        let err = project
            .save(&path)
            .expect_err("empty project_name must be rejected at save");
        assert!(
            matches!(err, ProjectError::EmptyProjectName),
            "unexpected error: {err}"
        );
        assert!(
            !path.exists(),
            "save must not write anything for an empty project_name"
        );

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn unknown_schema_version_rejected() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "unknown_schema_version_rejected"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let project = Project::new("first-flight", scene);
        let path = dir.join("project.blackbird.json");
        project.save(&path).expect("save project");

        let contents = std::fs::read_to_string(&path).expect("read saved project");
        let modified = contents.replacen("\"0.1.0\"", "\"9.9.9\"", 1);
        assert!(modified.contains("9.9.9"));
        std::fs::write(&path, modified).expect("write modified project");

        let err = Project::load(&path).expect_err("unknown schema version must be rejected");
        assert!(err.to_string().contains("9.9.9"), "unexpected error: {err}");

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn empty_or_missing_project_name_rejected() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "empty_or_missing_project_name_rejected"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let project = Project::new("first-flight", scene);
        let path = dir.join("project.blackbird.json");
        project.save(&path).expect("save project");
        let contents = std::fs::read_to_string(&path).expect("read saved project");

        let mut value: serde_json::Value =
            serde_json::from_str(&contents).expect("parse saved project");
        value["project_name"] = serde_json::Value::String(String::new());
        let empty_path = dir.join("empty_name.blackbird.json");
        let empty_contents =
            serde_json::to_string_pretty(&value).expect("serialize empty-name project");
        std::fs::write(&empty_path, empty_contents).expect("write empty-name project");
        let err = Project::load(&empty_path).expect_err("empty project_name must be rejected");
        assert!(
            matches!(err, ProjectError::EmptyProjectName),
            "unexpected error: {err}"
        );

        let mut value: serde_json::Value =
            serde_json::from_str(&contents).expect("parse saved project");
        if let Some(object) = value.as_object_mut() {
            let _ = object.remove("project_name");
        }
        let missing_path = dir.join("missing_name.blackbird.json");
        let missing_contents =
            serde_json::to_string_pretty(&value).expect("serialize missing-name project");
        std::fs::write(&missing_path, missing_contents).expect("write missing-name project");
        let err = Project::load(&missing_path).expect_err("missing project_name must be rejected");
        assert!(
            matches!(err, ProjectError::EmptyProjectName),
            "unexpected error: {err}"
        );

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn preflight_failing_scene_rejected() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "preflight_failing_scene_rejected"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let mut scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        scene.airfoil = None;
        let project = Project::new("panel-case", scene);
        let path = dir.join("project.blackbird.json");
        let contents = serde_json::to_string_pretty(&project).expect("serialize project");
        std::fs::write(&path, contents).expect("write project");

        let err = Project::load(&path).expect_err("preflight-failing scene must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("missing_airfoil"),
            "unexpected error: {message}"
        );

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn run_path_escape_rejected_and_missing_run_warns() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "run_path_escape_rejected_and_missing_run_warns"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let mut project = Project::new("first-flight", scene);
        project.runs = vec![ProjectRunRef {
            run_id: "run-escape".to_string(),
            scene_hash: "abc123".to_string(),
            path: "../x.json".to_string(),
        }];
        let escape_path = dir.join("escape.blackbird.json");
        project.save(&escape_path).expect("save escape project");
        let err = Project::load(&escape_path).expect_err("run path escape must be rejected");
        assert!(
            matches!(err, ProjectError::RunPathEscapes(_)),
            "unexpected error: {err}"
        );

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let mut project = Project::new("first-flight", scene);
        project.runs = vec![ProjectRunRef {
            run_id: "run-missing".to_string(),
            scene_hash: "abc123".to_string(),
            path: "runs/missing.json".to_string(),
        }];
        let missing_project_path = dir.join("missing_run.blackbird.json");
        project
            .save(&missing_project_path)
            .expect("save missing-run project");
        let report = Project::load(&missing_project_path).expect("missing run should only warn");
        assert!(report
            .missing_runs
            .contains(&"runs/missing.json".to_string()));
        assert_eq!(report.missing_runs, vec!["runs/missing.json".to_string()]);

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let mut project = Project::new("first-flight", scene);
        project.runs = vec![ProjectRunRef {
            run_id: "run-present".to_string(),
            scene_hash: "abc123".to_string(),
            path: "runs/present.json".to_string(),
        }];
        let present_project_path = dir.join("present_run.blackbird.json");
        project
            .save(&present_project_path)
            .expect("save present-run project");
        std::fs::write(dir.join("runs").join("present.json"), "{}")
            .expect("create present run file");
        let report = Project::load(&present_project_path).expect("present run should load");
        assert!(
            report.missing_runs.is_empty(),
            "unexpected missing runs: {:?}",
            report.missing_runs
        );

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn cli_round_trip_summary_matches_scene_hash() {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_project_test_{}_{}",
            std::process::id(),
            "cli_round_trip_summary_matches_scene_hash"
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let scene = CaseScene::first_flight_naca0012_scene().expect("first-flight scene");
        let project = Project::new("first-flight", scene);
        let path = dir.join("project.blackbird.json");
        project.save(&path).expect("save project");

        let report = Project::load(&path).expect("load project");
        let summary = report
            .project
            .summary(&report.missing_runs)
            .expect("project summary");
        let parsed: serde_json::Value =
            serde_json::from_str(&summary.to_string()).expect("summary JSON parses");
        assert_eq!(
            parsed["scene_hash"],
            serde_json::json!(project.scene_hash().expect("project scene hash"))
        );
        assert_eq!(parsed["project_name"].as_str(), Some("first-flight"));

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }
}
