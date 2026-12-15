//! `blackbird verify --ext <id>`: an extension's own gates, run by name.
//!
//! # Why this is separate from the core gate harness
//!
//! `blackbird verify` runs one case per CPU solver plus the canonical physics
//! suite, and its verdict is the repository's honesty record. A mod cannot
//! reach that code path: the gates live in their own crates, and the host's
//! `verify_gate:builtin.*` slots are sealed precisely so a mod cannot claim to
//! have replaced one (`blackbird_ext_abi::is_sealed_target`).
//!
//! What a mod *can* do is contribute a gate of its own, and this module runs
//! them. The core groups and the extension group are reported side by side and
//! never merged: `all_green` over the extension group means "every gate this
//! mod declared passed", which says nothing about the core gates, and the core
//! verdict says nothing about the mod.
//!
//! # The gate contract
//!
//! A capability declared with `"kind": "verify_gate"` answers one JSON object:
//!
//! ```json
//! {"passed": true, "detail": "20 nodes, 3 load cases, max residual 4e-12"}
//! ```
//!
//! `passed` is required and must be a boolean; `detail` is optional and is
//! carried into the report so a failure says more than "false". Anything else -
//! a list, a number, a missing `passed`, a string `"true"` - is a **failure**
//! with the shape named, never a silent pass: a gate that cannot say whether it
//! passed has not passed.

use blackbird_core::CancelToken;
use blackbird_ext_abi::CapabilityKind;

use crate::registry::ExtensionRegistry;
use crate::ExtHostError;

/// One extension gate's outcome.
#[derive(Debug, Clone)]
pub struct ExtGateOutcome {
    /// Extension that declared the gate.
    pub ext: String,
    /// Full capability address, `verify_gate:user.mymod.smoke`.
    pub address: String,
    /// `true` when the gate actually answered. A refused or malformed answer
    /// is `checked = true, passed = false`: the gate ran and did not pass.
    pub checked: bool,
    /// `true` when there was nothing to run (the extension declares no gate).
    pub skipped: bool,
    pub passed: bool,
    /// What the gate said, or why it did not pass.
    pub detail: String,
}

/// The extension half of a `verify` report.
#[derive(Debug, Clone)]
pub struct ExtVerifyReport {
    /// Extensions asked for, in the order `--ext` named them.
    pub requested: Vec<String>,
    pub gates: Vec<ExtGateOutcome>,
    /// Every requested extension declared at least one gate, and every gate
    /// that ran passed.
    ///
    /// An extension with no gate makes this `false`: `verify --ext user.x` is
    /// a claim that `user.x` was checked, and running nothing is not that.
    pub all_green: bool,
}

impl ExtVerifyReport {
    /// The one-line reason this report is not green, or `None`.
    ///
    /// A gate that never ran and a gate that ran and failed are different
    /// worlds, so they never share a sentence: "failed" would claim a
    /// measurement that was never taken.
    pub fn failure_reason(&self) -> Option<String> {
        if self.all_green {
            return None;
        }
        let failed: Vec<&str> = self
            .gates
            .iter()
            .filter(|g| !g.skipped && !g.passed)
            .map(|g| g.address.as_str())
            .collect();
        let skipped: Vec<&str> = self
            .gates
            .iter()
            .filter(|g| g.skipped)
            .map(|g| g.ext.as_str())
            .collect();
        let nothing = || {
            format!(
                "nothing was checked for {}: declare a `verify_gate` capability, or drop it \
                 from `--ext` (an unchecked extension is not a checked one)",
                skipped.join(", ")
            )
        };
        match (failed.is_empty(), skipped.is_empty()) {
            (true, true) => Some(
                "no extension gate ran: `--ext` named no extension with a `verify_gate` \
                 capability"
                    .to_string(),
            ),
            (true, false) => Some(nothing()),
            (false, true) => Some(format!("extension gate failed: {}", failed.join(", "))),
            (false, false) => Some(format!(
                "extension gate failed: {}; {}",
                failed.join(", "),
                nothing()
            )),
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.requested,
            "gates": self
                .gates
                .iter()
                .map(|g| {
                    serde_json::json!({
                        "ext": g.ext,
                        "address": g.address,
                        "checked": g.checked,
                        "skipped": g.skipped,
                        "passed": g.passed,
                        "detail": g.detail,
                    })
                })
                .collect::<Vec<_>>(),
            "all_green": self.all_green,
            "note": "extension gates only: they are not the core verify groups, and a green \
                     extension group says nothing about the core gates",
        })
    }
}

/// Runs every `verify_gate` the named extensions declare.
///
/// A named id that discovery did not find is refused by [`ExtensionRegistry::load`],
/// which names the id and the roots searched. A gate that refuses or answers a
/// shape this contract does not define is a failure, not an error: the caller
/// wants a verdict per gate, and one broken mod must not stop the others from
/// reporting.
pub fn run_extension_gates(
    registry: &mut ExtensionRegistry,
    ids: &[String],
) -> Result<ExtVerifyReport, ExtHostError> {
    let mut gates = Vec::new();
    // One token for the whole sweep: a `verify` a user interrupts has no
    // worker to join, so the token is what a long gate polls.
    let cancel = CancelToken::never();
    for id in ids {
        if !registry
            .entry(id)
            .map(|e| e.is_loaded())
            .unwrap_or(false)
        {
            let state = registry
                .entry(id)
                .map(|e| e.state.as_str().to_string())
                .unwrap_or_else(|| "not discovered".to_string());
            return Err(ExtHostError::BadState {
                id: id.clone(),
                state,
                remedy: "`blackbird ext list` shows what discovery found; a `--ext` id must \
                         name a loadable extension"
                    .to_string(),
            });
        }
        let declared: Vec<String> = registry
            .entry(id)
            .map(|e| {
                e.manifest
                    .capabilities
                    .iter()
                    .filter(|c| c.kind == CapabilityKind::VerifyGate)
                    .map(|c| blackbird_ext_abi::capability_address(CapabilityKind::VerifyGate, &c.id))
                    .collect()
            })
            .unwrap_or_default();
        if declared.is_empty() {
            gates.push(ExtGateOutcome {
                ext: id.clone(),
                address: format!("verify_gate:{id}"),
                checked: false,
                skipped: true,
                passed: false,
                detail: "this extension declares no `verify_gate` capability, so there was \
                         nothing to check"
                    .to_string(),
            });
            continue;
        }
        for address in declared {
            gates.push(run_one(registry, id, &address, &cancel));
        }
    }
    let all_green = !gates.is_empty() && gates.iter().all(|g| g.passed);
    Ok(ExtVerifyReport {
        requested: ids.to_vec(),
        gates,
        all_green,
    })
}

/// One gate: call it, then read its answer against the contract.
fn run_one(
    registry: &mut ExtensionRegistry,
    ext: &str,
    address: &str,
    cancel: &CancelToken,
) -> ExtGateOutcome {
    let mut outcome = ExtGateOutcome {
        ext: ext.to_string(),
        address: address.to_string(),
        checked: true,
        skipped: false,
        passed: false,
        detail: String::new(),
    };
    let answer = match registry.invoke(address, b"{}", cancel) {
        Ok(bytes) => bytes,
        Err(e) => {
            // A gate that threw did not pass. The error is the detail.
            outcome.detail = format!("the gate refused to answer: {e}");
            return outcome;
        }
    };
    let value: serde_json::Value = match serde_json::from_slice(&answer) {
        Ok(v) => v,
        Err(e) => {
            outcome.detail = format!(
                "the gate's answer is not JSON ({e}); expected `{{\"passed\": true, \
                 \"detail\": \"...\"}}`"
            );
            return outcome;
        }
    };
    let Some(object) = value.as_object() else {
        outcome.detail = format!(
            "the gate answered a {}, not an object; expected `{{\"passed\": bool, \
             \"detail\": \"...\"}}`",
            shape_of(&value)
        );
        return outcome;
    };
    match object.get("passed") {
        Some(serde_json::Value::Bool(passed)) => {
            outcome.passed = *passed;
            outcome.detail = object
                .get("detail")
                .and_then(|d| d.as_str())
                .unwrap_or(if *passed { "" } else { "the gate reported a failure" })
                .to_string();
        }
        Some(other) => {
            outcome.detail = format!(
                "`passed` is {}, not a boolean: a gate answers true or false, because a \
                 truthy string cannot be told apart from a typo",
                shape_of(other)
            );
        }
        None => {
            outcome.detail = format!(
                "the answer has no `passed` field (keys: {}); a gate must state its verdict",
                object.keys().cloned().collect::<Vec<_>>().join(", ")
            );
        }
    }
    outcome
}

fn shape_of(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "list",
        serde_json::Value::Object(_) => "object",
    }
}
