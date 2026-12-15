//! The one adapter between a scene and a loaded extension registry.
//!
//! `blackbird-solvers` owns `run_scene` and cannot depend on this crate, so it
//! names a narrow trait ([`SceneExtensionHost`]) and this module implements it
//! on [`ExtensionRegistry`]. Everything that needs a manifest — which
//! extension answers `SolverChoice::Extension`, whether anything overrides a
//! first-party solver, what provenance the receipt carries — is answered here.
//!
//! # The direct path is the real path
//!
//! With no edits and no extension solver, [`intercept_for`] answers `None`,
//! `applied_for_scene` answers an empty list, and the solve runs through
//! exactly the code an unmodded process runs. There is no "modded" copy of
//! the solvers to drift out of step, and an unmodded receipt keeps its bytes
//! and its SHA-256.

use std::path::Path;

use blackbird_core::{AppliedExtension, CancelToken, CaseScene, SolverChoice};
use blackbird_solvers::extension::{builtin_solver_address, SceneExtensionHost};
use blackbird_solvers::{
    ProgressEvent, SceneRunError, SceneRunOutput, run_scene_with_host,
};

use crate::registry::{BootProfile, ExtensionRegistry, ExtensionState};
use crate::ExtHostError;

/// Why a scene could not be run with extensions.
///
/// The two halves are kept apart on purpose: [`Self::Host`] is a refusal by
/// the host (a pin that cannot be satisfied, an extension that will not
/// load), and [`Self::Scene`] is a refusal from the solve itself (a solver
/// extension that answered badly, or a preflight blocker).
#[derive(Debug, thiserror::Error)]
pub enum ExtRunError {
    #[error(transparent)]
    Host(#[from] ExtHostError),
    #[error(transparent)]
    Scene(#[from] SceneRunError),
}

impl SceneExtensionHost for ExtensionRegistry {
    fn applied_for_scene(&self, scene: &CaseScene) -> Vec<AppliedExtension> {
        ExtensionRegistry::applied_for_scene(self, scene)
    }

    /// The address a loaded extension answers one sub-solver hook slot at.
    ///
    /// A hook slot is edited when a mod has a layer on it. `wrap` is refused by
    /// name: a hook's built-in answer is *in the point payload*
    /// (`nu_t_builtin_m2_s`, `coefficient_builtin`, `base_increment_rad`,
    /// `builtin_would_transition`), so there is no `inner` for a wrap to call.
    /// Treating a wrap as an override would report a modded answer as a wrapped
    /// one, which is a claim the host cannot make.
    fn hook_address(&self, slot: &str) -> Result<Option<String>, String> {
        let Some(slot) = self.slot(slot) else {
            return Ok(None);
        };
        let Some(top) = slot.active() else {
            return Ok(None);
        };
        if top.mode == blackbird_ext_abi::CapabilityMode::Wrap {
            return Err(format!(
                "`{}` wraps `{}` with a `wrap` layer, but a sub-solver hook has nothing to wrap: \
                 the built-in answer is in the point payload the hook is given \
                 (`*_builtin` fields), so answer with an edit instead",
                top.ext_id, slot.address
            ));
        }
        Ok(Some(slot.address.clone()))
    }

    fn intercept_for(&self, solver: &SolverChoice) -> Result<Option<String>, String> {
        match solver {
            SolverChoice::Extension {
                extension,
                capability,
                ..
            } => {
                let Some(entry) = self.entry(extension) else {
                    return Err(format!(
                        "no extension with id `{extension}` was discovered (roots: {}). \
                         `blackbird ext list` shows what discovery found",
                        self.roots()
                            .iter()
                            .map(|r| r.path.display().to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                };
                if entry.state != ExtensionState::Loaded {
                    return Err(format!(
                        "`{extension}` is discovered but `{}`, so this scene cannot run under \
                         it. Load it (`blackbird ext load {extension}`), or change the scene's \
                         `solver` back to a first-party one",
                        entry.state.as_str()
                    ));
                }
                let solvers: Vec<String> = entry
                    .manifest
                    .capabilities
                    .iter()
                    .filter(|c| c.kind == blackbird_ext_abi::CapabilityKind::Solver)
                    .map(|c| c.id.clone())
                    .collect();
                match capability {
                    Some(wanted) => {
                        let found = entry.manifest.capabilities.iter().find(|c| {
                            c.kind == blackbird_ext_abi::CapabilityKind::Solver
                                && (&c.id == wanted || &c.address() == wanted)
                        });
                        match found {
                            Some(decl) => Ok(Some(decl.address())),
                            None => Err(format!(
                                "`{extension}` declares no solver capability `{wanted}` \
                                 (declared solvers: {}). Fix the scene's `capability`, or add \
                                 the capability to extension.json",
                                if solvers.is_empty() {
                                    "none".to_string()
                                } else {
                                    solvers.join(", ")
                                }
                            )),
                        }
                    }
                    None => match solvers.len() {
                        1 => Ok(Some(format!("solver:{}", solvers[0]))),
                        0 => Err(format!(
                            "`{extension}` declares no `solver` capability, so a scene cannot \
                             name it as its solver (declared: {}). Either add a capability with \
                             `\"kind\": \"solver\"`, or call the extension from a script, the \
                             CLI (`blackbird ext call`), or an MCP `ext.*` tool",
                            entry
                                .manifest
                                .capabilities
                                .iter()
                                .map(|c| format!("{}:{}", c.kind.as_str(), c.id))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )),
                        // A choice the host cannot make is the scene's to
                        // make: picking one would run physics the author did
                        // not name.
                        _ => Err(format!(
                            "`{extension}` declares {} solver capabilities ({}), so the scene \
                             must say which one with `\"capability\": \"<id>\"`",
                            solvers.len(),
                            solvers.join(", ")
                        )),
                    },
                }
            }
            other => {
                let Some(address) = builtin_solver_address(other) else {
                    return Ok(None);
                };
                // Only an *edit* intercepts: an additive extension next to a
                // built-in solver does not change that solver's answer.
                Ok(self
                    .slot(address)
                    .filter(|s| s.is_edited())
                    .map(|s| s.address.clone()))
            }
        }
    }

    fn answer(
        &mut self,
        address: &str,
        args_json: &[u8],
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, String> {
        ExtensionRegistry::invoke(self, address, args_json, cancel).map_err(|e| e.to_string())
    }
}

/// Runs one scene, answering its extension solver and recording provenance.
///
/// Ordering matters and is deliberate:
///
/// 1. `ensure_for_scene` may load a `--profile auto` scene's pinned
///    extensions, so the pin check below sees the state the run will use.
/// 2. `check_pins` refuses a scene whose pin cannot be satisfied *before*
///    any solve, because a number produced under a different extension is
///    the failure pins exist to prevent.
/// 3. The solve runs through `run_scene_with_host`, which is
///    `run_scene` plus one question ("does anything answer for this
///    solver?") and one record ("what touched this run?").
pub fn run_scene_with_extensions(
    registry: &mut ExtensionRegistry,
    scene: &CaseScene,
    project_root: &Path,
    cancel: &CancelToken,
) -> Result<SceneRunOutput, ExtRunError> {
    run_scene_with_extensions_events(registry, scene, project_root, cancel, |_| {})
}

/// [`run_scene_with_extensions`], streaming progress to `sink`.
pub fn run_scene_with_extensions_events(
    registry: &mut ExtensionRegistry,
    scene: &CaseScene,
    project_root: &Path,
    cancel: &CancelToken,
    sink: impl FnMut(ProgressEvent),
) -> Result<SceneRunOutput, ExtRunError> {
    if registry.profile() == &BootProfile::SceneAuto {
        registry.ensure_for_scene(scene)?;
    }
    registry.check_pins(scene)?;
    Ok(run_scene_with_host(
        scene,
        project_root,
        cancel,
        registry,
        sink,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_core::scene::SceneExtensionPin;

    fn registry(dir: &Path) -> ExtensionRegistry {
        ExtensionRegistry::new(dir)
    }

    /// Gate (Mods.md §5): an unmodded run's receipt carries no
    /// `extensions_applied` field, so its bytes and SHA-256 are the ones the
    /// run produced before the extension system existed.
    #[test]
    fn an_empty_registry_intercepts_nothing_and_reports_no_provenance() {
        let dir = std::env::temp_dir().join(format!("bb-scene-host-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let reg = registry(&dir);
        let scene: CaseScene = serde_json::from_str(
            r#"{"schema_version":"0.1.0","case_name":"x",
                "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#,
        )
        .unwrap();
        assert!(reg.applied_for_scene(&scene).is_empty());
        assert_eq!(
            reg.intercept_for(&SolverChoice::Vlm {
                wing: Default::default()
            })
            .unwrap(),
            None,
            "nothing overrides the built-in VLM"
        );
    }

    /// Gate: a scene naming an extension that was never discovered is
    /// refused with the id and the roots that were searched, not silently
    /// solved by a built-in.
    #[test]
    fn an_undiscovered_extension_is_refused_by_id_and_roots() {
        let dir = std::env::temp_dir().join(format!("bb-scene-host2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let reg = registry(&dir);
        let err = reg
            .intercept_for(&SolverChoice::Extension {
                extension: "user.plasma_vlm".to_string(),
                capability: None,
                params: serde_json::Value::Null,
            })
            .unwrap_err();
        assert!(err.contains("user.plasma_vlm"), "{err}");
        assert!(err.contains("roots:"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Gate: a scene pinning an extension that is not loaded is refused
    /// before the solve, naming the pin and the remedy.
    #[test]
    fn a_pin_that_cannot_be_satisfied_refuses_the_run_before_any_solve() {
        let dir = std::env::temp_dir().join(format!("bb-scene-host3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let mut reg = registry(&dir);
        let scene: CaseScene = serde_json::from_str(
            r#"{"schema_version":"0.1.0","case_name":"pinned",
                "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},
                "extensions":[{"id":"user.missing"}]}"#,
        )
        .unwrap();
        let err = run_scene_with_extensions(&mut reg, &scene, &dir, &CancelToken::never())
            .unwrap_err();
        let text = err.to_string();
        assert!(text.contains("user.missing"), "{text}");
        assert!(text.contains("did not find it"), "{text}");
        // A well-formed pin is accepted by the scene parser; the refusal is
        // the host's, not the schema's.
        let _: SceneExtensionPin = scene.extensions[0].clone();
        std::fs::remove_dir_all(&dir).ok();
    }
}
