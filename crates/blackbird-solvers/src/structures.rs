//! The bridge from the shared case scene to `blackbird-structures`.
//!
//! `SolverChoice::Structures { scene }` carries a
//! `blackbird-structures::StructScene` as opaque JSON: core cannot name the
//! type because `blackbird-structures` depends on core, so this crate is
//! the one place that parses it, runs its preflight and calls its solver.
//!
//! The full preflight ([`preflight_scene`]) is what `run_scene`,
//! `blackbird scene validate` and the script host call. For every solver
//! other than `structures` it is exactly `blackbird_core::preflight`; for a
//! structures scene it appends the structural blockers and warnings so
//! validate and run agree, naming the same codes.

use std::path::{Path, PathBuf};

use blackbird_core::scene::{CaseScene, SolverChoice};
use blackbird_core::{PreflightIssue, PreflightReport};
use blackbird_structures::{
    preflight_struct_scene, run_struct_scene, RecoverError, StructRunOutput, StructScene,
};

/// Why a `SolverChoice::Structures` scene could not be parsed or solved.
#[derive(Debug, thiserror::Error)]
pub enum StructuresError {
    #[error("solver.structures.scene is not a valid structures scene: {0}")]
    BadScene(String),
    #[error("preflight blocker {code}: {message}")]
    Preflight { code: String, message: String },
    #[error("structures solve failed: {0}")]
    Solve(String),
}

/// Parses the opaque payload of a `SolverChoice::Structures` scene into the
/// owning crate's `StructScene`, through its own `from_json_str` (which also
/// gates `schema_version`, the same path `blackbird struct run` uses).
pub fn parse_struct_scene(value: &serde_json::Value) -> Result<StructScene, String> {
    let raw = serde_json::to_string(value).map_err(|e| e.to_string())?;
    StructScene::from_json_str(&raw).map_err(|e| e.to_string())
}

/// Where a structures scene's material library is looked up.
///
/// The documented order is: `materials/` beside `project_root` (the scene
/// file's directory for the CLI `run` command, the project root for MCP, the
/// daemon and the script host), else `materials/` in the working directory
/// (where `blackbird struct run` resolves it). When neither exists the
/// beside-project path is returned, so a missing material fails naming the
/// directory it looked in instead of guessing a file.
pub fn structures_materials_dir(project_root: &Path) -> PathBuf {
    let beside = project_root.join("materials");
    if beside.is_dir() {
        return beside;
    }
    let cwd = PathBuf::from("materials");
    if cwd.is_dir() {
        return cwd;
    }
    beside
}

/// The full preflight report for any scene on the shared run path.
///
/// For every non-structures solver this is `blackbird_core::preflight`
/// unchanged. For `SolverChoice::Structures` it parses the payload and
/// appends the structural preflight's blockers and warnings, then recomputes
/// `ok`. No other scene's report changes a byte.
pub fn preflight_scene(scene: &CaseScene, project_root: &Path) -> PreflightReport {
    let mut report = blackbird_core::preflight(scene);
    let SolverChoice::Structures { scene: value } = &scene.solver else {
        return report;
    };
    // A non-object payload was already refused by core preflight with
    // `bad_structures_scene`; do not report the same fault twice.
    if !value.is_object() {
        return report;
    }
    match parse_struct_scene(value) {
        Ok(struct_scene) => {
            let dir = structures_materials_dir(project_root);
            let own = preflight_struct_scene(&struct_scene, Some(&dir));
            report.blockers.extend(own.blockers);
            report.warnings.extend(own.warnings);
            report.ok = report.blockers.is_empty();
            report.summary = format!(
                "{}; structural solve: '{}', material '{}', {} node(s), {} element(s)",
                report.summary,
                struct_scene.case_name,
                struct_scene.material,
                struct_scene.mesh.nodes.len(),
                struct_scene.mesh.elements.len()
            );
        }
        Err(message) => {
            report.blockers.push(PreflightIssue {
                code: "bad_structures_scene".to_string(),
                message: format!(
                    "solver.scene (with solver.kind = \"structures\") does not parse as a \
                     blackbird-structures scene: {message}; fix the field named, or compare \
                     with cases/structures_cantilever/scene.json"
                ),
            });
            report.ok = false;
        }
    }
    report
}

/// Runs a structures payload through `blackbird-structures`, mapping its
/// preflight refusal to the shared blocker shape so `run_scene` can keep its
/// `SceneRunError::Preflight` contract.
pub fn run_structures_scene(
    value: &serde_json::Value,
    project_root: &Path,
) -> Result<StructRunOutput, StructuresError> {
    let struct_scene =
        parse_struct_scene(value).map_err(StructuresError::BadScene)?;
    let dir = structures_materials_dir(project_root);
    run_struct_scene(&struct_scene, Some(&dir)).map_err(|e| match e {
        RecoverError::Preflight { code, message } => StructuresError::Preflight { code, message },
        other => StructuresError::Solve(other.to_string()),
    })
}
