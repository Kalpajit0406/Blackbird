//! Vetted Rune module exposing ONLY the Blackbird Phase 1.5 scripting surface (§2.1).
//! No std::fs, std::process, std::net, env, or raw GPU/FFI access is exposed.

use rune::Module;
use rune::runtime::VmResult;

use crate::host::SharedHost;

fn json_to_rune(v: &serde_json::Value) -> VmResult<rune::Value> {
    match serde_json::from_value::<rune::Value>(v.clone()) {
        Ok(val) => VmResult::Ok(val),
        Err(e) => VmResult::panic(e.to_string()),
    }
}

fn rune_to_json(v: &rune::Value) -> VmResult<serde_json::Value> {
    match serde_json::to_value(v) {
        Ok(val) => VmResult::Ok(val),
        Err(e) => VmResult::panic(e.to_string()),
    }
}

/// Builds the vetted `blackbird` Rune module tree bound to `host`.
pub fn build_blackbird_modules(host: SharedHost) -> Result<Vec<Module>, rune::compile::ContextError> {
    // 1. scene::*
    let mut scene_mod = Module::with_crate("scene")?;
    {
        let h = host.clone();
        scene_mod
            .function("load", move |path: &str| -> VmResult<rune::Value> {
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                let scene = match guard.load_scene(path) {
                    Ok(s) => s,
                    Err(e) => return VmResult::panic(e),
                };
                match serde_json::to_value(scene) {
                    Ok(jv) => json_to_rune(&jv),
                    Err(e) => VmResult::panic(e.to_string()),
                }
            })
            .build()?;
    }
    {
        let h = host.clone();
        scene_mod
            .function("get", move |pointer: &str| -> VmResult<rune::Value> {
                let guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                match guard.get_pointer(pointer) {
                    Ok(val) => json_to_rune(&val),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }
    {
        let h = host.clone();
        scene_mod
            .function("set", move |pointer: &str, value: rune::Value| -> VmResult<String> {
                let json_val = match rune_to_json(&value) {
                    VmResult::Ok(v) => v,
                    VmResult::Err(e) => return VmResult::Err(e),
                };
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                match guard.set_pointer(pointer, json_val) {
                    Ok(hash) => VmResult::Ok(hash),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }
    {
        let h = host.clone();
        scene_mod
            .function("validate", move || -> VmResult<rune::Value> {
                let guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                match guard.validate_active_scene() {
                    Ok(rep) => json_to_rune(&rep),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }

    // 2. run::*
    let mut run_mod = Module::with_crate("run")?;
    {
        let h = host.clone();
        run_mod
            .function("submit", move |scene: rune::Value| -> VmResult<String> {
                let json_val = match rune_to_json(&scene) {
                    VmResult::Ok(v) => v,
                    VmResult::Err(e) => return VmResult::Err(e),
                };
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                match guard.submit_run(json_val) {
                    Ok(id) => VmResult::Ok(id),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }
    {
        let h = host.clone();
        run_mod
            .function("status", move |id: &str| -> VmResult<String> {
                let guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                if let Err(e) = guard.check_deadline() {
                    return VmResult::panic(e);
                }
                VmResult::Ok(
                    guard
                        .runs
                        .get(id)
                        .map(|r| r.status.clone())
                        .unwrap_or_else(|| "not_found".to_string()),
                )
            })
            .build()?;
    }
    {
        let h = host.clone();
        run_mod
            .function("results", move |id: &str| -> VmResult<rune::Value> {
                let guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                if let Err(e) = guard.check_deadline() {
                    return VmResult::panic(e);
                }
                let run = match guard.runs.get(id) {
                    Some(r) => r,
                    None => return VmResult::panic(format!("run_id '{id}' not found")),
                };
                if run.status == "cancelled" {
                    return VmResult::panic(format!(
                        "run '{id}' was cancelled; its results were released"
                    ));
                }
                let payload = serde_json::json!({
                    "receipt": run.receipt,
                    "results": run.results,
                });
                json_to_rune(&payload)
            })
            .build()?;
    }
    {
        let h = host.clone();
        run_mod
            .function("cancel", move |id: &str| -> VmResult<bool> {
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                if let Err(e) = guard.check_deadline() {
                    return VmResult::panic(e);
                }
                match guard.cancel_run(id) {
                    Ok(done) => VmResult::Ok(done),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }

    // 3. sweep::*
    let mut sweep_mod = Module::with_crate("sweep")?;
    {
        let h = host.clone();
        sweep_mod
            .function(
                "polar",
                move |scene: rune::Value, aoa_start: f64, aoa_end: f64, step: f64| -> VmResult<rune::Value> {
                    let json_val = match rune_to_json(&scene) {
                        VmResult::Ok(v) => v,
                        VmResult::Err(e) => return VmResult::Err(e),
                    };
                    let mut guard = match h.lock() {
                        Ok(g) => g,
                        Err(e) => return VmResult::panic(e.to_string()),
                    };
                    match guard.run_sweep_polar(json_val, aoa_start, aoa_end, step) {
                        Ok(res) => json_to_rune(&res),
                        Err(e) => VmResult::panic(e),
                    }
                },
            )
            .build()?;
    }

    // 4. data::*
    let mut data_mod = Module::with_crate("data")?;
    {
        let h = host.clone();
        data_mod
            .function(
                "weather",
                move |lat: f64, lon: f64, time_iso: &str| -> VmResult<rune::Value> {
                    let guard = match h.lock() {
                        Ok(g) => g,
                        Err(e) => return VmResult::panic(e.to_string()),
                    };
                    match guard.frozen_weather(lat, lon, time_iso) {
                        Ok(res) => json_to_rune(&res),
                        Err(e) => VmResult::panic(e),
                    }
                },
            )
            .build()?;
    }

    // 5. log::*
    let mut log_mod = Module::with_crate("log")?;
    {
        let h = host.clone();
        log_mod
            .function("info", move |msg: &str| -> VmResult<()> {
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                if let Err(e) = guard.check_deadline() {
                    return VmResult::panic(e);
                }
                tracing::info!(target: "blackbird_script", "{msg}");
                if let Err(e) = guard.push_log(format!("INFO: {msg}")) {
                    return VmResult::panic(e);
                }
                VmResult::Ok(())
            })
            .build()?;
    }
    {
        let h = host.clone();
        log_mod
            .function("warn", move |msg: &str| -> VmResult<()> {
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                if let Err(e) = guard.check_deadline() {
                    return VmResult::panic(e);
                }
                tracing::warn!(target: "blackbird_script", "{msg}");
                if let Err(e) = guard.push_log(format!("WARN: {msg}")) {
                    return VmResult::panic(e);
                }
                VmResult::Ok(())
            })
            .build()?;
    }

    // 6. math::*
    let mut math_mod = Module::with_crate("math")?;
    math_mod.function("min", |a: f64, b: f64| a.min(b)).build()?;
    math_mod.function("max", |a: f64, b: f64| a.max(b)).build()?;
    math_mod
        .function("clamp", |x: f64, lo: f64, hi: f64| -> VmResult<f64> {
            // `f64::clamp` panics when `lo > hi` or either bound is NaN, and a
            // panic inside a host function is a process abort, not a script
            // error: `math::clamp(x, 2.0, 1.0)` used to take the whole host
            // down. A bad bound is an error naming the call.
            if !(lo.is_finite() && hi.is_finite()) {
                return VmResult::panic(format!(
                    "math::clamp needs finite bounds; got lo={lo}, hi={hi}"
                ));
            }
            if lo > hi {
                return VmResult::panic(format!(
                    "math::clamp needs lo <= hi; got lo={lo}, hi={hi}"
                ));
            }
            if !x.is_finite() {
                return VmResult::panic(format!("math::clamp needs a finite value; got {x}"));
            }
            VmResult::Ok(x.clamp(lo, hi))
        })
        .build()?;
    math_mod
        .function("lerp", |a: f64, b: f64, t: f64| a + (b - a) * t)
        .build()?;
    // `ln` of a non-positive number is `-inf` or `NaN` in IEEE. Inside a script
    // that value then flows into a scene field and the run reports a
    // coefficient computed from a non-number, so the domain is checked here.
    math_mod
        .function("ln", |x: f64| -> VmResult<f64> {
            if !(x.is_finite() && x > 0.0) {
                return VmResult::panic(format!(
                    "math::ln needs a positive, finite argument; got {x}"
                ));
            }
            VmResult::Ok(x.ln())
        })
        .build()?;

    // 7. json::*
    //
    // Data conversion only: text in, Rune values out and back. This is the one
    // way a script (and a Rune-extension capability, which receives its
    // arguments as the JSON string `BB_EXT_ARGS`) can read a structured
    // request without the host rewriting the module body. It reaches no file,
    // no process and no network; `std::fs`/`std::net` stay uninstalled.
    let mut json_mod = Module::with_crate("json")?;
    json_mod
        .function("parse", |text: &str| -> VmResult<rune::Value> {
            match serde_json::from_str::<serde_json::Value>(text) {
                Ok(value) => json_to_rune(&value),
                Err(e) => VmResult::panic(format!("json::parse: {e}")),
            }
        })
        .build()?;
    json_mod
        .function("stringify", |value: rune::Value| -> VmResult<String> {
            let json = match rune_to_json(&value) {
                VmResult::Ok(v) => v,
                VmResult::Err(e) => return VmResult::Err(e),
            };
            match serde_json::to_string(&json) {
                Ok(text) => VmResult::Ok(text),
                Err(e) => VmResult::panic(format!("json::stringify: {e}")),
            }
        })
        .build()?;

    // 8. study::*
    //
    // Design studies run host-side: `std::fs` stays uninstalled in the
    // script, so a study file is read through the same scoped path
    // resolution as every other host file access, and the wall-clock
    // budget is enforced per sample (a study that outlasts the deadline
    // refuses by name instead of running past it).
    let mut study_mod = Module::with_crate("study")?;
    {
        let h = host.clone();
        study_mod
            .function("validate", move |path: &str| -> VmResult<rune::Value> {
                let guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                match guard.study_validate(path) {
                    Ok(res) => json_to_rune(&res),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }
    {
        let h = host.clone();
        study_mod
            .function("run", move |path: &str| -> VmResult<rune::Value> {
                let mut guard = match h.lock() {
                    Ok(g) => g,
                    Err(e) => return VmResult::panic(e.to_string()),
                };
                match guard.study_run(path) {
                    Ok(res) => json_to_rune(&res),
                    Err(e) => VmResult::panic(e),
                }
            })
            .build()?;
    }

    Ok(vec![
        scene_mod,
        run_mod,
        sweep_mod,
        data_mod,
        log_mod,
        math_mod,
        json_mod,
        study_mod,
    ])
}
