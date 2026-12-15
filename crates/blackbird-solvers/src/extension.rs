//! The seam between `run_scene` and a loaded extension host.
//!
//! # Why this is a trait and not a dependency
//!
//! `blackbird-ext-host` depends on this crate (it runs scripts and scenes),
//! so this crate cannot depend on it back. The host therefore implements
//! [`SceneExtensionHost`] and threads a `&mut dyn` through `run_scene`; a
//! caller with no host passes `None` and gets exactly the run it got before
//! extensions existed — same numbers, same receipt bytes, same hash.
//!
//! # What a solver extension may and may not do
//!
//! A solver extension answers one address (`solver:<namespace.id>`) with a
//! JSON object naming `cl`, `cd`, `cm` and, optionally, `attached_flow`,
//! `residual`, `note` and an opaque `data` object. It cannot answer with a
//! non-finite number: [`parse_solver_answer`] walks the whole payload and
//! refuses, naming the JSON path, because a `NaN` written into the headline
//! serializes as `null` and reads like a measured zero.
//!
//! It also cannot *delete* a core check. The sealed invariants (`bad_reynolds`,
//! `bad_alpha`, `bad_mach`, the VRAM ceiling, the receipt hash, `verify`)
//! live in `blackbird-core` and the ABI refuses an `override`/`wrap` that
//! names one before a single capability installs.

use blackbird_core::{AppliedExtension, CancelToken, CaseScene, HeadlineCoefficients, SolverChoice};

use crate::SceneRunError;

/// What `run_scene` needs from a host, and nothing more.
pub trait SceneExtensionHost {
    /// Provenance for the scene's receipt.
    ///
    /// Returning an empty list is the byte-identical path: the receipt then
    /// carries no `extensions_applied` field at all.
    fn applied_for_scene(&self, scene: &CaseScene) -> Vec<AppliedExtension>;

    /// The address that answers this scene instead of the built-in solver.
    ///
    /// - `SolverChoice::Extension` resolves to the extension's solver
    ///   capability, and is refused by name when the extension is not loaded,
    ///   declares no solver, or declares several.
    /// - A first-party solver resolves only when a loaded extension
    ///   overrides or wraps its `solver:builtin.<name>` address, so a plain
    ///   unmodded run keeps the direct path.
    ///
    /// `Ok(None)` means "run the built-in solver".
    fn intercept_for(&self, solver: &SolverChoice) -> Result<Option<String>, String>;

    /// Calls `address` and returns the raw JSON answer.
    fn answer(
        &mut self,
        address: &str,
        args_json: &[u8],
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, String>;

    /// The address a loaded extension answers one sub-solver hook slot at.
    ///
    /// `slot` is the first-party address (`solver_closure:builtin.wall_law`).
    /// `Ok(None)` means nothing edits that hook and the built-in answer stands,
    /// which is the byte-identical path. A default of `None` keeps a host that
    /// predates the hook seam compiling and honest: it says it supplies no hooks
    /// rather than pretending the slots are empty by accident.
    fn hook_address(&self, slot: &str) -> Result<Option<String>, String> {
        let _ = slot;
        Ok(None)
    }
}

/// The address a first-party solver answers at, for an extension to override.
///
/// The `builtin.` namespace is deliberate: `SEALED_TARGETS` holds
/// `builtin.core`, which is the whole preflight checker, so overriding
/// *everything* stays impossible while overriding one solver stays normal.
pub fn builtin_solver_address(solver: &SolverChoice) -> Option<&'static str> {
    Some(match solver {
        SolverChoice::Panel2d => "solver:builtin.panel_2d",
        SolverChoice::Vlm { .. } => "solver:builtin.vlm",
        SolverChoice::Propwash { .. } => "solver:builtin.propwash",
        SolverChoice::Unsteady { .. } => "solver:builtin.unsteady",
        SolverChoice::Rans { .. } => "solver:builtin.rans",
        SolverChoice::Cht { .. } => "solver:builtin.cht",
        SolverChoice::LbmPoiseuilleCpu { .. } => "solver:builtin.lbm_cpu",
        SolverChoice::GpuLbmBench { .. } => "solver:builtin.gpu_lbm_bench",
        SolverChoice::Rigid { .. } => "solver:builtin.rigid",
        SolverChoice::Structures { .. } => "solver:builtin.structures",
        // An extension solver has no first-party implementation to intercept;
        // its address comes from the host's own resolution.
        SolverChoice::Extension { .. } => return None,
    })
}

/// What a solver extension answered.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtensionSolverOutcome {
    pub cl: f64,
    pub cd: f64,
    pub cm: f64,
    pub attached_flow: bool,
    /// The mod's own convergence figure, `0.0` when it reports none.
    pub residual: f64,
    /// A sentence the receipt reader sees beside the coefficients.
    pub note: Option<String>,
    /// Whatever else the mod measured, kept under `extension_solver.data`.
    pub data: serde_json::Value,
}

impl ExtensionSolverOutcome {
    pub fn headline(&self) -> HeadlineCoefficients {
        HeadlineCoefficients {
            cl: self.cl,
            cd: self.cd,
            cm: self.cm,
            attached_flow: self.attached_flow,
        }
    }
}

/// The exact shape a solver extension answers with.
///
/// `deny_unknown_fields` is the point: a mod that answers `"CL"` (uppercase),
/// `"lift"`, or `"cl_ac"` is refused by name instead of having its number
/// silently dropped and its integral read as a zero lift.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SolverAnswer {
    cl: f64,
    cd: f64,
    cm: f64,
    #[serde(default)]
    attached_flow: bool,
    #[serde(default)]
    residual: f64,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    data: serde_json::Value,
}

/// Parses and fully validates a solver extension's answer.
///
/// Every refusal names `address` and the JSON path of the offending value, so
/// a mod author can find it without reading this source file.
pub fn parse_solver_answer(
    address: &str,
    bytes: &[u8],
) -> Result<ExtensionSolverOutcome, SceneRunError> {
    let out = |reason: String| SceneRunError::ExtensionOutput {
        address: address.to_string(),
        reason,
    };
    // A non-finite number cannot be written as strict JSON, but a mod is
    // arbitrary code and `serde_json` accepts `1e999` as an infinity on some
    // paths; the walk below catches both that and anything a `data` payload
    // smuggles in.
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| out(format!("it is not JSON: {e}")))?;
    // Explicitly, because serde will happily deserialize a two-element array
    // into a seven-field struct positionally, and a mod that answered a list
    // deserves to be told it answered a list.
    if !value.is_object() {
        return Err(out(format!(
            "it is not a JSON object but a {}: a solver extension answers `{{\"cl\": .., \
             \"cd\": .., \"cm\": ..}}`",
            match &value {
                serde_json::Value::Array(_) => "list",
                serde_json::Value::Null => "null",
                serde_json::Value::Bool(_) => "boolean",
                serde_json::Value::Number(_) => "number",
                serde_json::Value::String(_) => "string",
                serde_json::Value::Object(_) => "object",
            }
        )));
    }
    if let Some(path) = first_non_finite(&value, "") {
        return Err(out(format!(
            "it has a non-finite number at `{path}`: a solver extension must answer with finite \
             coefficients, because a NaN or infinity is serialized as JSON `null` and reads \
             like a measured zero. Guard the division that produced it"
        )));
    }
    // The other shape a non-finite number takes. `serde_json` writes NaN and
    // infinity as `null`, so a backend that serializes its answer through a
    // float-to-JSON step turns a bad division into a *null coefficient* —
    // which serde then refuses as "invalid type: null" without saying which
    // field. Naming it here is the difference between a mod author finding
    // their mistake and re-reading this file.
    for field in ["cl", "cd", "cm", "residual", "attached_flow"] {
        if value.get(field) == Some(&serde_json::Value::Null) {
            let slot = if field == "attached_flow" {
                "a boolean slot"
            } else {
                "a coefficient slot"
            };
            return Err(out(format!(
                "it answered `null` for `{field}`: JSON cannot represent a non-finite number, so \
                 `null` in {slot} is what a NaN or an infinity becomes when it is written out. \
                 Guard the division that produced it (for `attached_flow`, write `true`/`false` \
                 or omit the field)"
            )));
        }
    }
    let answer: SolverAnswer = serde_json::from_value(value).map_err(|e| {
        out(format!(
            "it does not match the solver answer schema: {e}. A solver extension answers \
             `{{\"cl\": .., \"cd\": .., \"cm\": ..}}` plus optional `attached_flow`, \
             `residual`, `note` and `data`"
        ))
    })?;
    Ok(ExtensionSolverOutcome {
        cl: answer.cl,
        cd: answer.cd,
        cm: answer.cm,
        attached_flow: answer.attached_flow,
        residual: answer.residual,
        note: answer.note,
        data: answer.data,
    })
}

/// The first JSON path whose number is not finite, depth-first.
fn first_non_finite(value: &serde_json::Value, path: &str) -> Option<String> {
    match value {
        serde_json::Value::Number(n) => match n.as_f64() {
            Some(f) if !f.is_finite() => Some(path.to_string()),
            _ => None,
        },
        serde_json::Value::Array(items) => items.iter().enumerate().find_map(|(i, item)| {
            first_non_finite(item, &format!("{path}[{i}]"))
        }),
        serde_json::Value::Object(map) => map.iter().find_map(|(key, item)| {
            let next = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            first_non_finite(item, &next)
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_solver() -> SolverChoice {
        SolverChoice::Vlm {
            wing: Default::default(),
        }
    }

    #[test]
    fn every_first_party_solver_has_one_stable_address_and_extension_has_none() {
        assert_eq!(
            builtin_solver_address(&SolverChoice::Panel2d),
            Some("solver:builtin.panel_2d")
        );
        assert_eq!(
            builtin_solver_address(&base_solver()),
            Some("solver:builtin.vlm")
        );
        assert_eq!(
            builtin_solver_address(&SolverChoice::Extension {
                extension: "user.x".to_string(),
                capability: None,
                params: serde_json::Value::Null,
            }),
            None,
            "an extension solver is not a first-party address"
        );
    }

    #[test]
    fn a_well_formed_answer_parses_with_defaults() {
        let out = parse_solver_answer("solver:user.x", br#"{"cl":0.5,"cd":0.02,"cm":-0.1}"#)
            .expect("valid");
        assert_eq!(out.cl, 0.5);
        assert!(!out.attached_flow);
        assert_eq!(out.residual, 0.0);
        assert!(out.note.is_none());
        assert_eq!(out.data, serde_json::Value::Null);
        assert_eq!(out.headline().cd, 0.02);
    }

    /// Gate (Mods.md §5): a mod answer with a non-finite number is refused
    /// **by field name**, not written as a JSON null beside a success receipt.
    #[test]
    fn a_non_finite_number_is_refused_by_json_path() {
        // `1e999` overflows f64. serde_json either parses it as an infinity
        // or refuses the document; both outcomes must name the address.
        let err = parse_solver_answer(
            "solver:user.x",
            br#"{"cl":1e999,"cd":0.02,"cm":0.0}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("solver:user.x"), "{err}");
        // A `data` payload is walked too: a mod that stashes a NaN in its own
        // object is refused, because that object reaches the results file.
        let nested = parse_solver_answer(
            "solver:user.x",
            br#"{"cl":0.1,"cd":0.2,"cm":0.3,"data":{"span":[1.0,2.0,"x"]}}"#,
        )
        .expect("a string in data is not a number, and is allowed through");
        assert_eq!(nested.cl, 0.1);
        let path = first_non_finite(
            &serde_json::json!({"data": {"rows": [0.0, 1.0]}, "ok": 1.0}),
            "",
        );
        assert_eq!(path, None);
    }

    #[test]
    fn a_misspelled_coefficient_is_refused_rather_than_dropped() {
        let err = parse_solver_answer("solver:user.x", br#"{"CL":0.5,"cd":0.02,"cm":0.0}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match the solver answer schema"), "{err}");
        let err = parse_solver_answer("solver:user.x", br#"{"cl":0.5,"cd":0.02,"cm":0.0,"extra":1}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("extra"), "{err}");
    }

    #[test]
    fn a_non_object_answer_is_refused_with_the_address() {
        let err = parse_solver_answer("solver:user.x", b"[1,2]")
            .unwrap_err()
            .to_string();
        assert!(err.contains("is not a JSON object"), "{err}");
    }

    /// Gate: a coefficient that arrives as `null` is refused *by field name*.
    ///
    /// JSON cannot hold NaN or infinity, so a backend that writes its answer
    /// through a float-to-JSON step turns `0.0 / 0.0` into `"cl": null`. Serde
    /// then says "invalid type: null" without saying which field, which is the
    /// message this test exists to replace.
    #[test]
    fn a_null_coefficient_is_refused_by_field_name() {
        let err = parse_solver_answer("solver:user.x", br#"{"cl":null,"cd":0.02,"cm":0.0}"#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("`null` for `cl`"), "{err}");
        assert!(err.contains("non-finite"), "{err}");
        // A null in an optional slot is also refused rather than defaulting to
        // zero: a mod that meant "unknown" must say nothing, not `null`.
        let err = parse_solver_answer(
            "solver:user.x",
            br#"{"cl":0.1,"cd":0.2,"cm":0.3,"residual":null}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("`null` for `residual`"), "{err}");
    }
}
