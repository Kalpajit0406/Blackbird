//! `DynamicLiveStepper`: a `LiveStepper` that forwards each step to a mod's
//! `live_stepper` capability.
//!
//! # Why a narrow host trait
//!
//! `blackbird-live` cannot depend on `blackbird-ext-host` (the host depends on
//! the solver crates the live tier uses), so this crate names the one thing the
//! bridge needs from a host — [`LiveStepperHost::invoke`] — and the adapter
//! that owns a registry implements it. The bridge is therefore testable with a
//! plain fake host, and the UI's `UiLiveHost` is the only registry adapter.
//!
//! # The wire protocol
//!
//! Each call to the capability is one JSON request object with an `op` field.
//! State is **carried in the request and returned in the answer**, not held
//! inside the mod: a Rune module runs fresh on every call, a WASM module's
//! memory survives, and a process child keeps its own variables, so a protocol
//! that relied on any of those would behave differently per backend. Carrying
//! the state makes every backend agree, and it makes a direct call sequence and
//! a `LiveHandle` run comparable step for step.
//!
//! ```json
//! {"op":"describe"}
//! {"name":"py_line","dt_s":0.01,"state":{"x":0.0},"fidelity_label":"optional"}
//!
//! {"op":"step","dt_s":0.01,"step_index":1,"sim_time_s":0.01,"state":{"x":0.0}}
//! {"state":{"x":0.02},
//!  "monitors":{"residual_or_error":0.0,"primary_metric":0.02,
//!              "secondary_metric":0.0,"mass_or_energy":1.0,
//!              "aux_metric":{"name":"optional","value":0.0}},
//!  "field":{"ScalarTrace":{"label":"py_line","primary":0.02,"secondary":0.0}}}
//!
//! {"op":"apply_parameter_update","sim_time_s":0.05,
//!  "update":{"AoA":6.0},"state":{"x":0.0}}
//! {"state":{"x":0.0,"aoa":6.0},
//!  "events":[{"sim_time_s":0.05,"parameter":"aoa","old_value":0.0,"new_value":6.0}]}
//! ```
//!
//! `step_index`, `sim_time_s` and `wall_time_ms` in the emitted
//! [`StepOutput`] are the bridge's own: the step counter advances by one per
//! call, the clock by the stepper's `dt_s`, and wall time is measured here.
//! Monitors and the field come from the mod, and every number in them is
//! checked (see [`parse_step_answer`]).
//!
//! # Non-finite answers are refused by path
//!
//! JSON cannot hold `NaN` or an infinity. A mod that divides by zero and writes
//! its answer through a float-to-JSON step produces `null`, and a literal
//! `1e999` overflows the parser. Both are refused with the JSON path and the
//! capability address instead of being read as a zero — the same rule the
//! solver bridge applies. The opaque `state` object is exempt from the `null`
//! rule (a mod may legitimately store `null` there); it is still walked for
//! non-finite numbers.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, NamedMonitor,
    ParameterUpdate, StepOutput,
};

/// The one thing `DynamicLiveStepper` needs from the process that owns a mod.
///
/// `address` is the capability address (`live_stepper:user.x.step` or an
/// edited first-party slot such as `live_stepper:builtin.poiseuille`);
/// `request_json` is one protocol request (see the module docs); the answer is
/// the capability's raw JSON bytes. A refusal is the host's error text and is
/// wrapped in [`LiveError::Solver`] with the address, so the live worker's
/// recorded error says which mod and why.
pub trait LiveStepperHost: Send {
    fn invoke(&mut self, address: &str, request_json: &[u8]) -> Result<Vec<u8>, String>;
}

/// One request in the `live_stepper` capability protocol.
///
/// Public so a test can drive the same mod directly with the same bytes the
/// bridge sends: a deterministic trajectory comparison between the bridge and
/// a direct call sequence must not use two hand-written request shapes.
#[derive(Debug, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LiveStepperRequest<'a> {
    Describe,
    Step {
        dt_s: f64,
        step_index: usize,
        sim_time_s: f64,
        state: &'a Value,
    },
    ApplyParameterUpdate {
        sim_time_s: f64,
        update: &'a ParameterUpdate,
        state: &'a Value,
    },
}

fn refuse(address: &str, reason: impl AsRef<str>) -> LiveError {
    LiveError::Solver(format!("live_stepper `{address}`: {}", reason.as_ref()))
}

fn invoke_host<H: LiveStepperHost + 'static>(
    address: &str,
    host: &Arc<Mutex<H>>,
    request: &[u8],
) -> Result<Vec<u8>, LiveError> {
    let mut guard = host.lock().map_err(|_| {
        refuse(
            address,
            "the extension host lock was poisoned by an earlier panic, so the mod \
             cannot be called safely",
        )
    })?;
    guard
        .invoke(address, request)
        .map_err(|e| refuse(address, format!("refused the call: {e}")))
}

/// Parses one answer, refusing invalid JSON, a non-object, or any non-finite
/// number by JSON path. `null` outside the opaque `state` (and the optional
/// fields named by `allow_null`) is refused by path too: `null` in a numeric
/// slot is what a NaN or an infinity becomes when it is written out.
fn parse_answer(
    address: &str,
    bytes: &[u8],
    what: &str,
    allow_null: impl Fn(&str) -> bool,
) -> Result<Value, LiveError> {
    let value: Value = serde_json::from_slice(bytes).map_err(|e| {
        let text = e.to_string();
        if text.contains("number out of range") {
            refuse(
                address,
                format!(
                    "answered {what} with a non-finite number ({text}): JSON cannot \
                     represent a NaN or an infinity and it is refused rather than read as \
                     a number. Guard the division that produced it"
                ),
            )
        } else {
            refuse(address, format!("answered {what} with invalid JSON: {text}"))
        }
    })?;
    if !value.is_object() {
        let kind = match &value {
            Value::Array(_) => "list",
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Object(_) => unreachable!(),
        };
        return Err(refuse(
            address,
            format!(
                "answered {what} with a {kind}, not a JSON object; the live_stepper \
                 protocol answers `{{...}}` objects"
            ),
        ));
    }
    if let Some(path) = first_non_finite(&value, "") {
        return Err(refuse(
            address,
            format!(
                "answered {what} with a non-finite number at `{path}`: a NaN or an \
                 infinity is refused rather than read as a number. Guard the division \
                 that produced it"
            ),
        ));
    }
    if let Some(path) = first_null(&value, "", &allow_null) {
        return Err(refuse(
            address,
            format!(
                "answered `null` at `{path}` in {what}: JSON cannot represent a non-finite \
                 number, so `null` in a numeric slot is what a NaN or an infinity becomes \
                 when it is written out. Guard the division that produced it"
            ),
        ));
    }
    Ok(value)
}

/// The first JSON path whose number is not finite, depth-first.
fn first_non_finite(value: &Value, path: &str) -> Option<String> {
    match value {
        Value::Number(n) => match n.as_f64() {
            Some(f) if !f.is_finite() => Some(path.to_string()),
            _ => None,
        },
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(i, item)| first_non_finite(item, &format!("{path}[{i}]"))),
        Value::Object(map) => map.iter().find_map(|(key, item)| {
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

/// The first `null` at a path `allow_null` does not exempt.
fn first_null(value: &Value, path: &str, allow_null: &impl Fn(&str) -> bool) -> Option<String> {
    match value {
        Value::Null => {
            if allow_null(path) {
                None
            } else {
                Some(path.to_string())
            }
        }
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(i, item)| first_null(item, &format!("{path}[{i}]"), allow_null)),
        Value::Object(map) => map.iter().find_map(|(key, item)| {
            let next = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            first_null(item, &next, allow_null)
        }),
        _ => None,
    }
}

/// `null` is allowed in the opaque state and in the optional protocol fields;
/// everywhere else it is the `NaN`-became-null case.
fn null_allowed_default(path: &str) -> bool {
    path == "state"
        || path.starts_with("state.")
        || path.starts_with("state[")
        || path == "fidelity_label"
        || path == "monitors.aux_metric"
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DescribeAnswer {
    name: String,
    #[serde(default)]
    fidelity_label: Option<String>,
    dt_s: f64,
    #[serde(default)]
    state: Value,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StepperMonitors {
    residual_or_error: f64,
    primary_metric: f64,
    secondary_metric: f64,
    mass_or_energy: f64,
    #[serde(default)]
    aux_metric: Option<NamedMonitor>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StepAnswer {
    #[serde(default)]
    state: Value,
    monitors: StepperMonitors,
    field: LiveFieldSnapshot,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateAnswer {
    #[serde(default)]
    state: Value,
    #[serde(default)]
    events: Vec<BcChangeEvent>,
}

fn schema_refusal(address: &str, what: &str, e: serde_json::Error) -> LiveError {
    refuse(
        address,
        format!(
            "answered {what} that does not match the live_stepper schema: {e}. See the \
             `live_stepper` protocol in Mods.md section 3.4"
        ),
    )
}

fn parse_describe_answer(address: &str, bytes: &[u8]) -> Result<DescribeAnswer, LiveError> {
    let value = parse_answer(address, bytes, "describe", null_allowed_default)?;
    let answer: DescribeAnswer =
        serde_json::from_value(value).map_err(|e| schema_refusal(address, "describe", e))?;
    if answer.name.trim().is_empty() {
        return Err(refuse(
            address,
            "answered an empty `name` in describe: the UI shows the name, and an empty \
             label names nothing",
        ));
    }
    if !(answer.dt_s.is_finite() && answer.dt_s > 0.0) {
        return Err(refuse(
            address,
            format!(
                "answered `dt_s` = {} in describe; the fixed-step accumulator needs a \
                 finite positive time step, otherwise no stable frame pacing exists",
                answer.dt_s
            ),
        ));
    }
    Ok(answer)
}

fn parse_step_answer(address: &str, bytes: &[u8]) -> Result<StepAnswer, LiveError> {
    let value = parse_answer(address, bytes, "step", null_allowed_default)?;
    serde_json::from_value(value).map_err(|e| schema_refusal(address, "step", e))
}

fn parse_update_answer(address: &str, bytes: &[u8]) -> Result<UpdateAnswer, LiveError> {
    fn allow(path: &str) -> bool {
        path == "state"
            || path.starts_with("state.")
            || path.starts_with("state[")
            || path == "events"
    }
    let value = parse_answer(address, bytes, "apply_parameter_update", allow)?;
    let answer: UpdateAnswer = serde_json::from_value(value)
        .map_err(|e| schema_refusal(address, "apply_parameter_update", e))?;
    for (i, event) in answer.events.iter().enumerate() {
        if event.parameter.trim().is_empty() {
            return Err(refuse(
                address,
                format!(
                    "answered `events[{i}].parameter` as an empty string in \
                     apply_parameter_update; a boundary-condition change must name the \
                     parameter it changed"
                ),
            ));
        }
    }
    Ok(answer)
}

/// A [`LiveStepper`] whose physics is a mod's `live_stepper` capability.
///
/// Construction calls the capability's `describe` operation once; the answer's
/// `dt_s` is the step the `LiveHandle` worker's `FixedDtAccumulator` paces,
/// and its `state` seeds the first `step`. Every subsequent call carries the
/// state the last answer returned.
pub struct DynamicLiveStepper<H: LiveStepperHost + 'static> {
    address: String,
    host: Arc<Mutex<H>>,
    name: String,
    fidelity_label: String,
    dt_s: f64,
    step_index: usize,
    sim_time_s: f64,
    state: Value,
}

impl<H: LiveStepperHost + 'static> DynamicLiveStepper<H> {
    /// Describes the capability and builds a stepper around it.
    ///
    /// A missing capability, an invalid answer, an empty name, a non-positive
    /// or non-finite `dt_s`, or a non-finite number anywhere in the describe
    /// answer is refused here — before a live handle is spawned, so the UI can
    /// say why the mode would not start.
    pub fn new(address: impl Into<String>, host: Arc<Mutex<H>>) -> Result<Self, LiveError> {
        let address = address.into();
        let request = serde_json::to_vec(&LiveStepperRequest::Describe)
            .map_err(|e| refuse(&address, format!("could not encode describe: {e}")))?;
        let bytes = invoke_host(&address, &host, &request)?;
        let describe = parse_describe_answer(&address, &bytes)?;
        let fidelity_label = describe
            .fidelity_label
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                format!(
                    "extension live stepper `{}` (reported numbers are the mod's own)",
                    address
                )
            });
        Ok(Self {
            address,
            host,
            name: describe.name,
            fidelity_label,
            dt_s: describe.dt_s,
            step_index: 0,
            sim_time_s: 0.0,
            state: describe.state,
        })
    }

    /// The capability address this stepper calls.
    pub fn address(&self) -> &str {
        &self.address
    }

    /// The state the last answer returned (the opaque protocol state).
    pub fn state(&self) -> &Value {
        &self.state
    }
}

impl<H: LiveStepperHost + 'static> LiveStepper for DynamicLiveStepper<H> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity_label(&self) -> String {
        self.fidelity_label.clone()
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        let next_step = self.step_index + 1;
        let next_time = self.sim_time_s + self.dt_s;
        let request = serde_json::to_vec(&LiveStepperRequest::Step {
            dt_s: self.dt_s,
            step_index: next_step,
            sim_time_s: next_time,
            state: &self.state,
        })
        .map_err(|e| refuse(&self.address, format!("could not encode step: {e}")))?;
        let bytes = invoke_host(&self.address, &self.host, &request)?;
        let answer = parse_step_answer(&self.address, &bytes)?;
        let wall_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.step_index = next_step;
        self.sim_time_s = next_time;
        self.state = answer.state;
        let monitors = MonitorSample {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms,
            residual_or_error: answer.monitors.residual_or_error,
            primary_metric: answer.monitors.primary_metric,
            secondary_metric: answer.monitors.secondary_metric,
            mass_or_energy: answer.monitors.mass_or_energy,
            aux_metric: answer.monitors.aux_metric,
        };
        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms,
            monitors,
            field: answer.field,
        })
    }

    fn apply_parameter_update(
        &mut self,
        upd: &ParameterUpdate,
    ) -> Result<Vec<BcChangeEvent>, LiveError> {
        let request = serde_json::to_vec(&LiveStepperRequest::ApplyParameterUpdate {
            sim_time_s: self.sim_time_s,
            update: upd,
            state: &self.state,
        })
        .map_err(|e| refuse(&self.address, format!("could not encode the parameter update: {e}")))?;
        let bytes = invoke_host(&self.address, &self.host, &request)?;
        let answer = parse_update_answer(&self.address, &bytes)?;
        self.state = answer.state;
        Ok(answer.events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A deterministic fake host implementing the protocol over an opaque
    /// state `{x, aoa}`: each step adds `dt_s * (2 + aoa)` to `x`.
    struct LinearHost {
        bad_step: Option<&'static str>,
        bad_describe: Option<&'static str>,
    }

    impl LinearHost {
        fn good() -> Self {
            Self {
                bad_step: None,
                bad_describe: None,
            }
        }
    }

    impl LiveStepperHost for LinearHost {
        fn invoke(&mut self, _address: &str, request_json: &[u8]) -> Result<Vec<u8>, String> {
            let req: Value = serde_json::from_slice(request_json).map_err(|e| e.to_string())?;
            match req["op"].as_str().unwrap_or("") {
                "describe" => {
                    if let Some(bad) = self.bad_describe {
                        return Ok(bad.as_bytes().to_vec());
                    }
                    Ok(serde_json::to_vec(&json!({
                        "name": "fake_linear",
                        "fidelity_label": "fake linear test stepper",
                        "dt_s": 0.01,
                        "state": {"x": 0.0, "aoa": 0.0}
                    }))
                    .unwrap())
                }
                "step" => {
                    if let Some(bad) = self.bad_step {
                        return Ok(bad.as_bytes().to_vec());
                    }
                    let x = req["state"]["x"].as_f64().unwrap_or(0.0);
                    let aoa = req["state"]["aoa"].as_f64().unwrap_or(0.0);
                    let dt = req["dt_s"].as_f64().ok_or("missing dt_s")?;
                    let nx = x + dt * (2.0 + aoa);
                    Ok(serde_json::to_vec(&json!({
                        "state": {"x": nx, "aoa": aoa},
                        "monitors": {
                            "residual_or_error": dt,
                            "primary_metric": nx,
                            "secondary_metric": aoa,
                            "mass_or_energy": 1.0,
                            "aux_metric": {"name": "nx_aux", "value": nx}
                        },
                        "field": {"ScalarTrace": {"label": "fake", "primary": nx, "secondary": aoa}}
                    }))
                    .unwrap())
                }
                "apply_parameter_update" => {
                    let x = req["state"]["x"].as_f64().unwrap_or(0.0);
                    let old = req["state"]["aoa"].as_f64().unwrap_or(0.0);
                    let new = req["update"]["AoA"].as_f64().unwrap_or(old);
                    Ok(serde_json::to_vec(&json!({
                        "state": {"x": x, "aoa": new},
                        "events": [{
                            "sim_time_s": req["sim_time_s"].as_f64().unwrap_or(0.0),
                            "parameter": "aoa",
                            "old_value": old,
                            "new_value": new
                        }]
                    }))
                    .unwrap())
                }
                other => Err(format!("unknown op `{other}`")),
            }
        }
    }

    fn linear_stepper() -> DynamicLiveStepper<LinearHost> {
        DynamicLiveStepper::new(
            "live_stepper:user.fake.step",
            Arc::new(Mutex::new(LinearHost::good())),
        )
        .expect("the fake host describes a valid stepper")
    }

    fn step_or_panic(stepper: &mut DynamicLiveStepper<LinearHost>) -> StepOutput {
        stepper.step().expect("the fake host answers a valid step")
    }

    /// Gate: two fresh `DynamicLiveStepper`s run the same deterministic
    /// trajectory, `step_index`/`sim_time_s` advance by the stepper's own
    /// `dt_s`, and `apply_parameter_update` reaches the mod and changes the
    /// next step's output.
    #[test]
    fn a_dynamic_stepper_steps_deterministically_and_forwards_parameter_updates() {
        let mut a = linear_stepper();
        let mut b = linear_stepper();
        assert_eq!(a.name(), "fake_linear");
        assert_eq!(a.dt_s(), 0.01);
        assert_eq!(a.fidelity_label(), "fake linear test stepper");
        assert_eq!(a.address(), "live_stepper:user.fake.step");

        let mut trajectory_a = Vec::new();
        let mut trajectory_b = Vec::new();
        for i in 1..=3_usize {
            let out_a = step_or_panic(&mut a);
            let out_b = step_or_panic(&mut b);
            assert_eq!(out_a.step_index, i);
            assert_eq!(out_b.step_index, i);
            // The same arithmetic the bridge does: repeated addition of dt.
            let t = i as f64 * 0.01_f64;
            assert!(
                (out_a.sim_time_s - t).abs() <= 1e-12,
                "sim_time {}",
                out_a.sim_time_s
            );
            assert_eq!(out_a.sim_time_s, out_b.sim_time_s);
            assert_eq!(out_a.monitors.primary_metric, out_b.monitors.primary_metric);
            assert_eq!(out_a.monitors.step_index, i);
            assert_eq!(out_a.monitors.sim_time_s, out_a.sim_time_s);
            assert_eq!(out_a.monitors.residual_or_error, 0.01);
            assert_eq!(out_a.monitors.mass_or_energy, 1.0);
            assert_eq!(
                out_a.monitors.aux_metric,
                Some(NamedMonitor {
                    name: "nx_aux".to_string(),
                    value: out_a.monitors.primary_metric
                })
            );
            assert_eq!(out_a.field, out_b.field);
            trajectory_a.push(out_a.monitors.primary_metric);
            trajectory_b.push(out_b.monitors.primary_metric);
        }
        assert_eq!(trajectory_a, trajectory_b, "two runs must be identical");
        // x after 3 steps with aoa = 0: 0.02 + 0.02 + 0.02 = 0.06 (to rounding).
        assert!((trajectory_a[2] - 0.06).abs() < 1e-12, "{trajectory_a:?}");
        assert_eq!(a.state()["x"].as_f64(), Some(trajectory_a[2]));
        assert_eq!(a.state()["aoa"].as_f64(), Some(0.0));

        // A parameter update reaches the mod: aoa = 2 doubles the increment.
        let events = a
            .apply_parameter_update(&ParameterUpdate::AoA(2.0))
            .expect("the fake host accepts AoA");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].parameter, "aoa");
        assert_eq!(events[0].old_value, 0.0);
        assert_eq!(events[0].new_value, 2.0);
        assert!((events[0].sim_time_s - 0.03).abs() < 1e-12);
        assert_eq!(a.state()["aoa"].as_f64(), Some(2.0));

        let after = step_or_panic(&mut a);
        let delta = after.monitors.primary_metric - trajectory_a[2];
        assert!(
            (delta - 0.01 * 4.0).abs() < 1e-12,
            "the update must change the next step's increment: delta = {delta}"
        );
        assert_eq!(after.monitors.secondary_metric, 2.0);
        assert_eq!(after.step_index, 4);
        // The stepper that did not receive the update keeps the old rate.
        let b_after = step_or_panic(&mut b);
        assert!((b_after.monitors.primary_metric - 0.08).abs() < 1e-12);
    }

    /// Gate: a mod that answers a non-finite number (an overflowing literal or
    /// a `null` where a number belongs) is refused by JSON path and address,
    /// and the opaque state is allowed to carry `null`.
    #[test]
    fn a_non_finite_or_null_answer_is_refused_by_path() {
        let address = "live_stepper:user.fake.step";
        let null_primary = r#"{"state":{"x":0.0},
            "monitors":{"residual_or_error":0.0,"primary_metric":null,
                        "secondary_metric":0.0,"mass_or_energy":0.0},
            "field":{"ScalarTrace":{"label":"fake","primary":0.0,"secondary":0.0}}}"#;
        let mut stepper = DynamicLiveStepper::new(
            address,
            Arc::new(Mutex::new(LinearHost {
                bad_step: Some(null_primary),
                bad_describe: None,
            })),
        )
        .expect("describe is valid");
        let err = stepper.step().expect_err("a null number must be refused");
        let text = err.to_string();
        assert!(text.contains(address), "{text}");
        assert!(text.contains("non-finite"), "{text}");
        assert!(text.contains("`monitors.primary_metric`"), "{text}");

        let overflow = r#"{"state":{"x":0.0},
            "monitors":{"residual_or_error":0.0,"primary_metric":1e999,
                        "secondary_metric":0.0,"mass_or_energy":0.0},
            "field":{"ScalarTrace":{"label":"fake","primary":0.0,"secondary":0.0}}}"#;
        let mut stepper = DynamicLiveStepper::new(
            address,
            Arc::new(Mutex::new(LinearHost {
                bad_step: Some(overflow),
                bad_describe: None,
            })),
        )
        .expect("describe is valid");
        let err = stepper.step().expect_err("an overflowing number must be refused");
        let text = err.to_string();
        assert!(text.contains("non-finite"), "{text}");
        assert!(text.contains(address), "{text}");

        // `null` inside the opaque state is a value the mod may store.
        let null_state = r#"{"state":{"x":null,"note":null},
            "monitors":{"residual_or_error":0.0,"primary_metric":0.02,
                        "secondary_metric":0.0,"mass_or_energy":1.0},
            "field":{"ScalarTrace":{"label":"fake","primary":0.02,"secondary":0.0}}}"#;
        let mut stepper = DynamicLiveStepper::new(
            address,
            Arc::new(Mutex::new(LinearHost {
                bad_step: Some(null_state),
                bad_describe: None,
            })),
        )
        .expect("describe is valid");
        let out = stepper.step().expect("null in the opaque state is allowed");
        assert_eq!(out.monitors.primary_metric, 0.02);
        assert!(stepper.state()["x"].is_null());

        // A describe answer with a non-positive `dt_s` cannot be paced.
        let bad_dt = r#"{"name":"bad","dt_s":0.0}"#;
        let err = DynamicLiveStepper::new(
            address,
            Arc::new(Mutex::new(LinearHost {
                bad_step: None,
                bad_describe: Some(bad_dt),
            })),
        )
        .err()
        .expect("dt_s = 0 must be refused");
        let text = err.to_string();
        assert!(text.contains("dt_s"), "{text}");
        assert!(text.contains(address), "{text}");
    }

    /// A host refusal is wrapped with the capability address so the live
    /// worker's recorded error names which mod refused.
    #[test]
    fn a_host_refusal_names_the_capability() {
        struct RefusingHost;
        impl LiveStepperHost for RefusingHost {
            fn invoke(&mut self, _address: &str, _request_json: &[u8]) -> Result<Vec<u8>, String> {
                Err("no capability provides this id".to_string())
            }
        }
        let err = DynamicLiveStepper::new(
            "live_stepper:user.gone.step",
            Arc::new(Mutex::new(RefusingHost)),
        )
        .err()
        .expect("a refused describe must fail construction");
        let text = err.to_string();
        assert!(text.contains("live_stepper:user.gone.step"), "{text}");
        assert!(text.contains("no capability provides this id"), "{text}");
    }
}
