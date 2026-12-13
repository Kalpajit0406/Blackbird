//! MCP server (`blackbird-mcp`) serving stdio JSON-RPC for:
//! - `run.submit`, `run.status`, `run.results`, `run.cancel` (via `PersistentJobQueue`)
//! - `script.run`, `script.check` (via `blackbird-script`, path-scoped)
//! - `aircraft.build`, `aircraft.list` (via `blackbird-cad`, path-scoped)
//! - `vlm.avl` (via `blackbird-solvers`, path-scoped): parse an AVL
//!   `.avl` geometry file and solve its first lifting surface with the VLM

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use blackbird_core::{AircraftAssembly, CaseScene, selection_list_json};
use blackbird_daemon::{DaemonConfig, PersistentJobQueue};
use blackbird_script::{AdmissionReport, ScriptConfig, ScriptOutcome, check_script, run_script};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScriptSourceInput {
    Text { source: String },
    Path { path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptTaskSubmission {
    pub task_id: String,
    pub status: String,
    pub script_sha256: String,
}

/// Resolves a project-relative path, rejecting `..` escapes and absolute paths.
///
/// When the path exists, its canonical form must still sit under the canonical project
/// root, so a symlink inside the tree cannot redirect a read outside it.
pub fn resolve_project_script_path(project_root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("absolute path '{rel}' rejected"));
    }
    for c in p.components() {
        if matches!(c, Component::ParentDir | Component::Prefix(_) | Component::RootDir) {
            return Err(format!("path '{rel}' escapes project directory"));
        }
    }
    let joined = project_root.join(p);
    if joined.exists() {
        let root = project_root
            .canonicalize()
            .map_err(|e| format!("project root '{}' is unusable: {e}", project_root.display()))?;
        let real = joined
            .canonicalize()
            .map_err(|e| format!("path '{rel}' cannot be resolved: {e}"))?;
        if !real.starts_with(&root) {
            return Err(format!(
                "path '{rel}' escapes project directory through a link ({})",
                real.display()
            ));
        }
    }
    Ok(joined)
}

/// Reads an optional numeric argument, refusing a key that is present but not a
/// finite number.
///
/// The physics tools used `args.get(k).and_then(|v| v.as_f64()).unwrap_or(d)`,
/// so `{"alpha_deg": "4"}` (a string) or `{"alpha": 4}` (a typo) silently solved
/// at the default angle and returned a plausible coefficient. A present key with
/// the wrong type is now an error naming the key and the type found.
fn num_arg(args: &Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() => Ok(x),
            Some(x) => Err(format!("'{key}' must be finite, got {x}")),
            None => Err(format!(
                "'{key}' must be a number, got {}",
                value_kind(v)
            )),
        },
    }
}

/// Reads an optional non-negative integer argument (counts, step counts, seeds).
///
/// Same contract as [`num_arg`]: a key that is present but not a non-negative
/// integer is an error naming the key, not a silent fall back to the default
/// count. `2.5` and `-3` are refused rather than truncated.
fn count_arg(args: &Value, key: &str, default: u64) -> Result<u64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => match v.as_u64() {
            Some(x) => Ok(x),
            None => match v.as_f64() {
                Some(x) if x.is_finite() => Err(format!("'{key}' must be a non-negative integer, got {x}")),
                Some(_) => Err(format!("'{key}' must be finite, got {}", v)),
                None => Err(format!("'{key}' must be an integer, got {}", value_kind(v))),
            },
        },
    }
}

/// Reads an optional strictly positive number argument (a length, a pitch, a
/// distance).
///
/// A length is not a hint: `leg_a.max(0.1)` used to turn a requested 0.05 m leg
/// into a 0.1 m one, so the answer described a shape the caller did not ask for.
/// Same contract as [`num_arg`] -- absent means the default, present-and-bad is
/// an error naming the key.
fn pos_arg(args: &Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(_) => {
            let v = num_arg(args, key, default)?;
            if v > 0.0 {
                Ok(v)
            } else {
                Err(format!("'{key}' must be > 0, got {v}"))
            }
        }
    }
}

/// Reads an optional string argument (a project-relative path, a units flag).
///
/// Absent and `null` both mean "not given". A key that is present with another
/// type is an **error naming the key**, for the same reason [`num_arg`] is: the
/// call sites used
/// `args.get(k).and_then(|v| v.as_str()).ok_or("missing 'k'")`, so
/// `{"out_dir": 123}` was reported as *missing* -- the client retried with the
/// same wrong value -- and, worse, the two `msh_path` / `mesh_path` call sites
/// matched on `Some(...)` only, so a wrong-typed path fell silently into the
/// built-in demo geometry and answered with coefficients for a body the caller
/// never asked for.
fn str_arg<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(v) => Err(format!("'{key}' must be a string, got {}", value_kind(v))),
    }
}

/// Reads a string argument the tool cannot run without.
///
/// Same contract as [`str_arg`]: absent is `missing '<key>'`, present-and-typed
/// wrongly names the key and the type found.
fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    str_arg(args, key)?.ok_or_else(|| format!("missing '{key}'"))
}

fn value_kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn load_source(project_root: &Path, input: &ScriptSourceInput) -> Result<String, String> {
    match input {
        ScriptSourceInput::Text { source } => Ok(source.clone()),
        ScriptSourceInput::Path { path } => {
            let full = resolve_project_script_path(project_root, path)?;
            std::fs::read_to_string(&full)
                .map_err(|e| format!("failed to read '{}': {e}", full.display()))
        }
    }
}

/// Loads an aircraft assembly from a project-relative file: either a
/// standalone assembly JSON or a scene JSON carrying an `aircraft`
/// field (recognised by having both `case_name` and `aircraft`).
/// Returns the parsed assembly plus its JSON value for the cad build.
/// The assembly is structurally validated before it is returned.
pub fn load_project_assembly(project_root: &Path, rel: &str) -> Result<(AircraftAssembly, Value), String> {
    let full = resolve_project_script_path(project_root, rel)?;
    let raw = std::fs::read_to_string(&full)
        .map_err(|e| format!("failed to read '{}': {e}", full.display()))?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let assembly_value = match value.get("aircraft") {
        Some(aircraft) if value.get("case_name").is_some() => aircraft.clone(),
        _ => value,
    };
    let assembly: AircraftAssembly =
        serde_json::from_value(assembly_value.clone()).map_err(|e| e.to_string())?;
    assembly.validate().map_err(|e| e.to_string())?;
    Ok((assembly, assembly_value))
}

/// Builds every component of a project-relative assembly file into
/// validated STL meshes under a project-relative output directory.
/// Returns the cad build report. No mass is included: materials
/// resolution lives in the CLI layer, not in MCP (see F10 spec §5).
pub fn mcp_aircraft_build(
    project_root: &Path,
    assembly_rel: &str,
    out_rel: &str,
) -> Result<Value, String> {
    let (_assembly, assembly_value) = load_project_assembly(project_root, assembly_rel)?;
    let out_dir = resolve_project_script_path(project_root, out_rel)?;
    let report = blackbird_cad::build_aircraft(&assembly_value, &out_dir)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&report).map_err(|e| e.to_string())
}

/// Lists the components of a project-relative assembly file by name.
pub fn mcp_aircraft_list(project_root: &Path, assembly_rel: &str) -> Result<Value, String> {
    let (assembly, _value) = load_project_assembly(project_root, assembly_rel)?;
    let components: Vec<Value> = assembly
        .components
        .iter()
        .map(|c| {
            json!({
                "name": c.name,
                "kind": c.kind,
                "material": c.material,
                "params": c.params,
            })
        })
        .collect();
    Ok(json!(components))
}

/// Lists the named selections of a project-relative scene file, with
/// a `resolved` flag per selection. Same JSON shape as
/// `blackbird selection list`. Read-only: dangling references are
/// listed, not failed on. No materials resolution here (CLI-only).
pub fn mcp_selection_list(project_root: &Path, scene_rel: &str) -> Result<Value, String> {
    let full = resolve_project_script_path(project_root, scene_rel)?;
    let raw = std::fs::read_to_string(&full)
        .map_err(|e| format!("failed to read '{}': {e}", full.display()))?;
    let scene = CaseScene::from_json_str(&raw).map_err(|e| e.to_string())?;
    Ok(selection_list_json(&scene))
}

/// Parses a project-relative AVL `.avl` geometry file and solves its
/// first lifting surface with the Blackbird VLM. Returns the same JSON
/// shape as `blackbird vlm --avl`. Paths are project-scoped exactly
/// like `aircraft.list`: absolute paths and `..` escapes are rejected.
/// Alpha/mach default to 5 deg / 0.0 when omitted.
pub fn mcp_vlm_avl(
    project_root: &Path,
    avl_rel: &str,
    alpha_deg: f64,
    mach: f64,
) -> Result<Value, String> {
    let full = resolve_project_script_path(project_root, avl_rel)?;
    let text =
        std::fs::read_to_string(&full).map_err(|e| format!("failed to read '{}': {e}", full.display()))?;
    let file = blackbird_solvers::parse_avl(&text).map_err(|e| e.to_string())?;
    blackbird_solvers::avl_solve_json(&file, avl_rel, alpha_deg, mach).map_err(|e| e.to_string())
}

pub fn mcp_script_check(
    project_root: &Path,
    input: &ScriptSourceInput,
) -> Result<AdmissionReport, String> {
    let source = load_source(project_root, input)?;
    check_script(&source).map_err(|e| e.to_string())
}

pub fn mcp_script_run(
    daemon_cfg: &DaemonConfig,
    project_root: &Path,
    input: &ScriptSourceInput,
    seed: u64,
) -> Result<(ScriptTaskSubmission, std::thread::JoinHandle<Result<ScriptOutcome, String>>), String> {
    if !daemon_cfg.scripts.enabled {
        return Err("scripting is disabled in daemon config (scripts.enabled = false)".to_string());
    }
    let source = load_source(project_root, input)?;
    let report = check_script(&source).map_err(|e| e.to_string())?;
    let task_id = format!("task-script-{}", &report.script_sha256[..12]);
    let cfg = ScriptConfig {
        instruction_budget: daemon_cfg.scripts.default_instruction_budget,
        wall_clock_timeout_ms: daemon_cfg.scripts.default_timeout_ms,
        seed,
        project_root: project_root.to_path_buf(),
        ..Default::default()
    };
    let handle = std::thread::spawn(move || run_script(&source, None, &cfg).map_err(|e| e.to_string()));
    Ok((
        ScriptTaskSubmission {
            task_id,
            status: "submitted".to_string(),
            script_sha256: report.script_sha256,
        },
        handle,
    ))
}

/// Stateful MCP JSON-RPC dispatcher for stdio transport.
pub struct McpServer {
    pub project_root: PathBuf,
    pub daemon_cfg: DaemonConfig,
    pub queue: PersistentJobQueue,
    pub script_tasks: Arc<Mutex<HashMap<String, Result<ScriptOutcome, String>>>>,
}

/// Wraps a tool result as MCP `content` text.
///
/// Every dispatch arm used `serde_json::to_string(&x).unwrap()`, so a
/// serialisation failure (a struct field that refuses to become JSON) panicked
/// the request handler and took the whole stdio loop with it. A serialisation
/// failure is now a normal tool error that names itself.
fn text_content<T: serde::Serialize>(value: &T) -> Result<Value, String> {
    let text = serde_json::to_string(value)
        .map_err(|e| format!("serializing the tool result failed: {e}"))?;
    Ok(json!({ "content": [{ "type": "text", "text": text }] }))
}

impl McpServer {
    pub fn new(project_root: PathBuf) -> Result<Self, String> {
        let state_file = project_root.join(".blackbird").join("jobs.json");
        let queue = PersistentJobQueue::open(state_file, project_root.clone())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            project_root,
            daemon_cfg: DaemonConfig::default(),
            queue,
            script_tasks: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn handle_jsonrpc_line(&self, line: &str) -> Option<Value> {
        let req: Value = serde_json::from_str(line).ok()?;
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2026-07-28",
                "serverInfo": { "name": "blackbird-mcp", "version": env!("CARGO_PKG_VERSION") },
                "capabilities": { "tools": {} }
            })),
            "tools/list" => Ok(json!({
                "tools": [
                    { "name": "run.submit", "description": "Submit a scene JSON to the persistent daemon queue (returns task_id immediately)" },
                    { "name": "run.status", "description": "Poll run status by task_id" },
                    { "name": "run.results", "description": "Fetch completed run receipt & results by task_id" },
                    { "name": "run.cancel", "description": "Cancel a queued/running job by task_id" },
                    { "name": "script.check", "description": "Admission-check a Rune script without executing it" },
                    { "name": "script.run", "description": "Submit a Rune script as an async task" },
                    { "name": "aircraft.build", "description": "Build every component of a project-relative aircraft assembly JSON into validated STL meshes (returns the build report; no mass — materials resolution is CLI-only)" },
                    { "name": "aircraft.list", "description": "List the components of a project-relative aircraft assembly JSON by name" },
                    { "name": "selection.list", "description": "List the named selections of a project-relative scene JSON with resolved flags and material assignments (same JSON as `blackbird selection list`; read-only, no materials resolution)" },
                    { "name": "vlm.avl", "description": "Parse a project-relative AVL .avl geometry file and solve its first lifting surface with the VLM (returns the same JSON as `blackbird vlm --avl`)" },
                    { "name": "cfd.rans_unstructured", "description": "Run unstructured Gmsh .msh v2 FVM RANS (project-relative msh_path or built-in channel)" },
                    { "name": "cfd.lbm_external", "description": "Run 3D external-flow D3Q19 LBM with Bouzidi walls and Smagorinsky LES" },
                    { "name": "cfd.vlm_viscous", "description": "Run compressible + viscous-coupled 3D VLM wing polar point" },
                    { "name": "multiphysics.cht", "description": "Run coupled Conjugate Heat Transfer (CHT)" },
                    { "name": "multiphysics.acoustics", "description": "Run FWH compact-dipole + Helmholtz duct modes" },
                    { "name": "multiphysics.emag", "description": "Run 2D Maxwell-FEM magnetostatics + eddy-current skin depth" },
                    { "name": "multiphysics.fsi", "description": "Run 2-way coupled aeroelastic flutter FSI sweep" },
                    { "name": "opt.doe_nsga2", "description": "Run Latin Hypercube DOE + RBF surrogate + NSGA-II Pareto optimization" },
                    { "name": "cluster.inventory", "description": "Probe multi-GPU adapter inventory" },
                    { "name": "cad.sketch", "description": "Solve a 2D parametric constraint sketch" },
                    { "name": "cad.feature_tree", "description": "Evaluate a parametric SolidWorks-style feature tree" },
                    { "name": "cad.mates", "description": "Solve 3D assembly mates, interference, sheet metal bend allowance, and 2D SVG drawing" },
                ]
            })),
            "tools/call" => self.call_tool(&params),
            _ => Err(format!("unknown method '{method}'")),
        };

        let id = id?;
        Some(match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err(msg) => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": msg } }),
        })
    }

    fn call_tool(&self, params: &Value) -> Result<Value, String> {
        let name = req_str(params, "name").map_err(|_| "missing tool name".to_string())?;
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        match name {
            "run.submit" => {
                let scene_val = args.get("scene").cloned().ok_or("missing 'scene' argument")?;
                let scene: CaseScene = serde_json::from_value(scene_val).map_err(|e| e.to_string())?;
                let task_id = self.queue.submit(scene, false).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "task_id": task_id, "status": "submitted" }).to_string() }] }))
            }
            "run.status" => {
                let task_id = req_str(&args, "task_id")?;
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "task_id": rec.job_id, "status": rec.status, "progress": rec.progress }).to_string() }] }))
            }
            "run.results" => {
                let task_id = req_str(&args, "task_id")?;
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "receipt": rec.receipt, "results": rec.results }).to_string() }] }))
            }
            "run.cancel" => {
                let task_id = req_str(&args, "task_id")?;
                let cancelled = self.queue.cancel(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "cancelled": cancelled }).to_string() }] }))
            }
            "script.check" => {
                let input: ScriptSourceInput = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let rep = mcp_script_check(&self.project_root, &input)?;
                text_content(&rep)
            }
            "script.run" => {
                let seed = count_arg(&args, "seed", 0)?;
                let input: ScriptSourceInput = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let (sub, handle) = mcp_script_run(&self.daemon_cfg, &self.project_root, &input, seed)?;
                let tid = sub.task_id.clone();
                let tasks = self.script_tasks.clone();
                std::thread::spawn(move || {
                    if let Ok(res) = handle.join() {
                        // A poisoned map is reported on stderr rather than
                        // panicking this worker, so the server loop survives and
                        // the missing task id is visible from `run.status`.
                        match tasks.lock() {
                            Ok(mut map) => {
                                map.insert(tid, res);
                            }
                            Err(_) => eprintln!(
                                "blackbird-mcp: script task store lock was poisoned; \
                                 the result for a finished script is not recorded"
                            ),
                        }
                    }
                });
                text_content(&sub)
            }
            "aircraft.build" => {
                let assembly_path = req_str(&args, "assembly_path")?;
                let out_dir = req_str(&args, "out_dir")?;
                let rep = mcp_aircraft_build(&self.project_root, assembly_path, out_dir)?;
                text_content(&rep)
            }
            "aircraft.list" => {
                let assembly_path = req_str(&args, "assembly_path")?;
                let list = mcp_aircraft_list(&self.project_root, assembly_path)?;
                text_content(&list)
            }
            "selection.list" => {
                let scene_path = req_str(&args, "scene")?;
                let list = mcp_selection_list(&self.project_root, scene_path)?;
                text_content(&list)
            }
            "vlm.avl" => {
                let avl_path = req_str(&args, "avl_path")?;
                let alpha = num_arg(&args, "alpha_deg", 5.0)?;
                let mach = num_arg(&args, "mach", 0.0)?;
                let out = mcp_vlm_avl(&self.project_root, avl_path, alpha, mach)?;
                text_content(&out)
            }
            "cfd.rans_unstructured" => {
                use blackbird_solvers::rans::RansModel;
                use blackbird_solvers::unstructured_rans::{
                    UnstructuredFluidMesh, UnstructuredRansConfig, solve_unstructured_rans,
                };
                // With no `msh_path` this runs the built-in 16x8 channel. The
                // sibling `cfd.lbm_external` labels its demo cube in the result,
                // and this one did not: an agent got a channel answer with
                // nothing saying the geometry was not its own. The label is
                // returned beside the numbers now.
                let (msh_str, input_source) =
                    match str_arg(&args, "msh_path")? {
                        Some(rel) => {
                            let p = resolve_project_script_path(&self.project_root, rel)?;
                            (
                                std::fs::read_to_string(&p).map_err(|e| {
                                    format!("failed to read '{}': {e}", p.display())
                                })?,
                                format!("mesh:{rel}"),
                            )
                        }
                        None => (
                            UnstructuredFluidMesh::generate_channel_msh2(16, 8, 2.0, 0.5),
                            "built-in 16x8 channel (no msh_path given)".to_string(),
                        ),
                    };
                let re = num_arg(&args, "re", 1e5)?;
                let iters = count_arg(&args, "iters", 25)? as usize;
                let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh_str).map_err(|e| e.to_string())?;
                let res = solve_unstructured_rans(
                    &mesh,
                    &UnstructuredRansConfig {
                        model: RansModel::KOmegaSst,
                        reynolds: re,
                        freestream_u: 1.0,
                        ref_area: 1.0,
                        ref_chord: 1.0,
                        iterations: iters,
                        moment_ref_m: [0.0; 3],
                        inlet_pressure_pa: None,
                        target_mass_flow: None,
                        use_wall_function: false,
                        scalable_wall_function: false,
                        use_second_order_convection: false,
                        momentum_residual_tol: 0.0,
                        max_iterations: 0,
                    },
                )
                .map_err(|e| e.to_string())?;
                // The label belongs in the payload, not on the `content`
                // wrapper: an agent reads the payload, and `text_content` wraps
                // whatever it is given, so inserting after the wrap would put the
                // field beside `content` where the tool's own readers never look.
                let mut payload = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                payload["input_source"] = json!(input_source);
                payload["gate_note"] = json!(
                    "unstructured RANS: the S1 mesh-import path runs on a real .msh; \
                     the S2 force/moment and S3 h-refinement gates are NOT met, so these \
                     coefficients are measured on this mesh and are not validated against \
                     reference data"
                );
                text_content(&payload)
            }
            "cfd.lbm_external" => {
                use blackbird_gpu::external_lbm::{
                    DEFAULT_INLET_VELOCITY, external_lattice_for_bounds, mesh_bounds,
                    solve_external_lbm_3d, voxelize_mesh_to_grid,
                };
                if args.get("nx").is_some() || args.get("ny").is_some() || args.get("nz").is_some()
                {
                    return Err("'nx'/'ny'/'nz' are no longer accepted: the lattice spacing follows from 'res' (cells across the body) so that cells stay cubic; pass 'res' instead".to_string());
                }
                let cells_across = count_arg(&args, "res", 20)? as usize;
                let re = num_arg(&args, "re", 1000.0)?;
                let steps = count_arg(&args, "steps", 15)? as usize;
                // Real geometry when the caller supplies a validated mesh file; otherwise the
                // built-in demo cube, and the answer says so.
                let (positions, triangles, input_source, input_note) =
                    match str_arg(&args, "mesh_path")? {
                        Some(rel) => {
                            let units_flag = req_str(&args, "units").map_err(|e| {
                                format!(
                                    "{e}; 'units' is required with 'mesh_path' \
                                     (m | mm | in) and is never guessed"
                                )
                            })?;
                            let units = blackbird_cad::CadUnits::from_flag(units_flag)
                                .map_err(|e| e.to_string())?;
                            let path = resolve_project_script_path(&self.project_root, rel)?;
                            let mesh = blackbird_cad::load_and_validate_mesh(&path, units)
                                .map_err(|e| e.to_string())?;
                            (
                                mesh.vertices_m,
                                mesh.triangles,
                                format!("mesh:{rel}"),
                                format!(
                                    "validated mesh (watertight={}, volume_m3={:.6e})",
                                    mesh.report.watertight, mesh.report.volume_m3
                                ),
                            )
                        }
                        None => {
                            let pos = [
                                [0.4, 0.35, 0.35], [0.6, 0.35, 0.35], [0.6, 0.65, 0.35], [0.4, 0.65, 0.35],
                                [0.4, 0.35, 0.65], [0.6, 0.35, 0.65], [0.6, 0.65, 0.65], [0.4, 0.65, 0.65],
                            ];
                            let tris = [
                                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
                            ];
                            (
                                pos.to_vec(),
                                tris.to_vec(),
                                "built-in demo cube".to_string(),
                                "no mesh_path given: a 0.2-cube, not user geometry".to_string(),
                            )
                        }
                    };
                let bounds = mesh_bounds(&positions).ok_or(
                    "mesh has no finite vertices to voxelise".to_string(),
                )?;
                let frame = external_lattice_for_bounds(bounds, cells_across)
                    .map_err(|e| e.to_string())?;
                let grid = voxelize_mesh_to_grid(
                    &positions,
                    &triangles,
                    frame.domain_min,
                    frame.domain_max,
                    frame.nx,
                    frame.ny,
                    frame.nz,
                )
                .map_err(|e| e.to_string())?;
                // Reference length and area come from the voxelised body, so cd
                // is a coefficient for this geometry rather than for the box.
                let ref_len_cells = grid.projected_height_cells();
                let ref_area_cells = grid.frontal_area_cells();
                if ref_len_cells <= 0.0 || ref_area_cells <= 0.0 {
                    return Err("voxelisation produced no solid cells; raise 'res' or check that the mesh encloses a volume".to_string());
                }
                let res = solve_external_lbm_3d(
                    &grid,
                    DEFAULT_INLET_VELOCITY,
                    re,
                    ref_len_cells,
                    ref_area_cells,
                    steps,
                )
                .map_err(|e| e.to_string())?;
                let mut payload = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                payload["input_source"] = json!(input_source);
                payload["input_note"] = json!(input_note);
                payload["grid"] = json!([frame.nx, frame.ny, frame.nz]);
                payload["lattice"] = json!({
                    "cells_across_body": cells_across,
                    "h": frame.h,
                    "domain_min": frame.domain_min,
                    "domain_max": frame.domain_max,
                });
                payload["s4_gate_note"] = json!(
                    "external-flow LBM is a benchmark: the S4 cylinder gate (Cd within 5% at Re 25,000) is NOT met on this host"
                );
                Ok(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
            }
            "cfd.vlm_viscous" => {
                use blackbird_solvers::vlm::{VlmWingConfig, solve_vlm_viscous_wing};
                let span_m = num_arg(&args, "span_m", 8.0)?;
                let chord_m = num_arg(&args, "chord_m", 1.0)?;
                let alpha_deg = num_arg(&args, "alpha_deg", 4.0)?;
                let mach = num_arg(&args, "mach", 0.45)?;
                let re = num_arg(&args, "reynolds", 3e6)?;
                let tc = num_arg(&args, "thickness_ratio", 0.12)?;
                let res = solve_vlm_viscous_wing(
                    &VlmWingConfig {
                        span_m,
                        root_chord_m: chord_m,
                        tip_chord_m: chord_m,
                        alpha_deg,
                        mach,
                        n_span: 16,
                        n_chord: 4,
                        ground_height_m: None,
                    },
                    re,
                    tc,
                )
                .map_err(|e| e.to_string())?;
                let mut out = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                if let Some(obj) = out.as_object_mut() {
                    obj.insert(
                        "inputs".to_string(),
                        json!({
                            "span_m": span_m, "chord_m": chord_m, "alpha_deg": alpha_deg,
                            "mach": mach, "reynolds": re, "thickness_ratio": tc,
                        }),
                    );
                }
                text_content(&out)
            }
            "multiphysics.cht" => {
                use blackbird_solvers::cht::{ChtConfig, solve_conjugate_heat_transfer};
                let wall_thickness_m = 0.01;
                let k_solid_w_mk = num_arg(&args, "k_solid", 160.0)?;
                let h_conv_w_m2k = num_arg(&args, "h_conv", 450.0)?;
                let t_base_k = num_arg(&args, "t_base", 450.0)?;
                let t_fluid_inf_k = num_arg(&args, "t_inf", 300.0)?;
                let n_solid_cells = 24;
                let res = solve_conjugate_heat_transfer(&ChtConfig {
                    wall_thickness_m,
                    k_solid_w_mk,
                    h_conv_w_m2k,
                    t_base_k,
                    t_fluid_inf_k,
                    n_solid_cells,
                })
                .map_err(|e| e.to_string())?;
                let mut out = serde_json::to_value(&res).map_err(|e| e.to_string())?;
                if let Some(obj) = out.as_object_mut() {
                    obj.insert(
                        "inputs".to_string(),
                        json!({
                            "wall_thickness_m": wall_thickness_m, "k_solid": k_solid_w_mk,
                            "h_conv": h_conv_w_m2k, "t_base": t_base_k,
                            "t_inf": t_fluid_inf_k, "n_solid_cells": n_solid_cells,
                        }),
                    );
                }
                text_content(&out)
            }
            "multiphysics.acoustics" => {
                use blackbird_solvers::acoustics::{solve_fwh_compact_dipole, solve_helmholtz_duct_modes_hz};
                let duct_l = num_arg(&args, "duct_length_m", 1.0)?;
                let c_s = num_arg(&args, "c_sound_m_s", 343.0)?;
                // Real force history when supplied; otherwise a labelled demo
                // signal, because an FWH integral over invented data is not a measurement.
                // Units matter: the compact dipole takes a FORCE history in newtons.
                let (f_hist, dt_s, excitation) = match args.get("force_hist_n") {
                    Some(v) => {
                        let hist: Vec<f64> = v
                            .as_array()
                            .ok_or("'force_hist_n' must be an array of numbers")?
                            .iter()
                            .map(|x| x.as_f64().ok_or("'force_hist_n' must contain only numbers"))
                            .collect::<Result<_, _>>()?;
                        if hist.len() < 8 {
                            return Err("'force_hist_n' needs at least 8 samples".to_string());
                        }
                        let dt = args
                            .get("dt_s")
                            .and_then(|d| d.as_f64())
                            .filter(|d| *d > 0.0)
                            .ok_or("'dt_s' (positive sample spacing) is required with 'force_hist_n'")?;
                        (hist, dt, "caller-supplied force_hist_n".to_string())
                    }
                    None => {
                        let hist: Vec<f64> = (0..64)
                            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin())
                            .collect();
                        (
                            hist,
                            1e-3,
                            "built-in 10 N, 50 Hz sine demo signal (not measured data; pass 'force_hist_n' + 'dt_s' for a real force history)"
                                .to_string(),
                        )
                    }
                };
                let fwh = solve_fwh_compact_dipole(&f_hist, dt_s, [0.0, 0.0, 10.0], c_s)
                    .map_err(|e| e.to_string())?;
                let modes = solve_helmholtz_duct_modes_hz(duct_l, c_s, 40)
                    .map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "fwh": fwh,
                    "helmholtz_modes_hz": modes,
                    "excitation_source": excitation,
                }).to_string() }] }))
            }
            "multiphysics.emag" => {
                use blackbird_emag::{eddy_current_skin_depth_and_loss, solve_magnetostatics_2d};
                let freq = num_arg(&args, "freq_hz", 400.0)?;
                let jz = num_arg(&args, "jz", 1e6)?;
                let (delta_m, p_eddy) =
                    eddy_current_skin_depth_and_loss(freq, 1000.0, 2.0e6, 1.2, 0.00035)
                        .map_err(|e| e.to_string())?;
                let emag = solve_magnetostatics_2d(
                    &[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [0.05, 0.05]],
                    &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
                    &[1.0; 4],
                    &[jz; 4],
                    &[true, true, true, true, false],
                )
                .map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "magnetostatics": emag,
                    "skin_depth_m": delta_m,
                    "eddy_loss_w_m3": p_eddy,
                    "geometry_source": "built-in 5-node square demo mesh (x, y in metres); not caller geometry",
                }).to_string() }] }))
            }
            "multiphysics.fsi" => {
                use blackbird_live::fsi::{AeroelasticConfig, solve_typical_section_flutter};
                let u_max = num_arg(&args, "velocity_m_s", 25.0)?;
                let n_speeds = count_arg(&args, "n_speeds", 10)? as usize;
                let res = solve_typical_section_flutter(&AeroelasticConfig::default(), u_max, n_speeds)
                .map_err(|e| format!("{e}"))?;
                text_content(&res)
            }
            "opt.doe_nsga2" => {
                use blackbird_opt::{RbfSurrogate, latin_hypercube_sample, nsga2_minimize};
                let samples = count_arg(&args, "samples", 16)? as usize;
                let gens = count_arg(&args, "generations", 20)? as usize;
                let bounds = [(0.0, 1.0), (0.0, 1.0)];
                let x = latin_hypercube_sample(&bounds, samples, 42).map_err(|e| e.to_string())?;
                let y: Vec<f64> = x.iter().map(|v| (v[0] - 0.3).powi(2) + (v[1] - 0.7).powi(2)).collect();
                let rbf = RbfSurrogate::fit(&x, &y, 0.5).map_err(|e| e.to_string())?;
                let pareto = nsga2_minimize(&bounds, 24, gens, 7, |v| {
                    vec![v[0].powi(2) + v[1].powi(2), (v[0] - 1.0).powi(2) + v[1].powi(2)]
                })
                .map_err(|e| e.to_string())?;
                let front0: Vec<_> = pareto.into_iter().filter(|i| i.rank == 0).collect();
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "lhs_samples": x.len(),
                    "rbf_pred_at_opt": rbf.predict(&[0.3, 0.7]).map_err(|e| e.to_string())?,
                    "pareto_front_0": front0,
                    "objective": "built-in demo objective (distance to (0.3,0.7) for the RBF; two shifted circles for NSGA-II), not a solver case",
                }).to_string() }] }))
            }
            "cluster.inventory" => {
                let inv = blackbird_cluster::probe_multi_gpu_inventory();
                text_content(&inv)
            }
            "cad.sketch" => {
                use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
                // A leg length is a dimension. `leg_a.max(0.1)` used to solve
                // a 0.1 m triangle when 0.05 m was asked for.
                let leg_a = pos_arg(&args, "leg_a", 3.0)?;
                let leg_b = pos_arg(&args, "leg_b", 4.0)?;
                let mut sk = Sketch2d {
                    points: vec![
                        SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                        SketchPoint { id: 1, x: leg_a * 0.9, y: 0.15, fixed: false },
                        SketchPoint { id: 2, x: 0.2, y: leg_b * 1.1, fixed: false },
                    ],
                    constraints: vec![
                        SketchConstraint::Horizontal { a: 0, b: 1 },
                        SketchConstraint::Vertical { a: 0, b: 2 },
                        SketchConstraint::Distance { a: 0, b: 1, dist: leg_a },
                        SketchConstraint::Distance { a: 0, b: 2, dist: leg_b },
                    ],
                };
                let rep = sk.solve(40, 1e-9).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "report": rep,
                    "points": sk.points,
                    "geometry_source": "built-in right-triangle sketch (leg_a x leg_b); horizontal + vertical + two distance constraints",
                }).to_string() }] }))
            }
            "cad.feature_tree" => {
                use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
                // A pitch is a length and a count is at least one. The old
                // `count.max(1)` / `pitch.max(0.01)` answered a different
                // question than the one asked.
                let count = count_arg(&args, "pattern_count", 4)? as usize;
                if count == 0 {
                    return Err("'pattern_count' must be at least 1, got 0".to_string());
                }
                let pitch = pos_arg(&args, "pitch_m", 0.25)?;
                let mut tree = FeatureTree::default();
                tree.features.push(FeatureNode {
                    id: "BaseExtrude".into(),
                    suppressed: false,
                    op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.2, depth_m: 0.5 },
                });
                tree.features.push(FeatureNode {
                    id: "RibPattern".into(),
                    suppressed: false,
                    op: FeatureOp::LinearPattern { count, spacing_x_m: pitch },
                });
                let body = tree.evaluate().map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "active_feature_count": body.active_feature_count,
                    "vertex_count": body.positions.len(),
                    "triangle_count": body.triangles.len(),
                    "geometry_source": "built-in 1x0.2x0.5 m extrude + linear pattern demo",
                }).to_string() }] }))
            }
            "cad.mates" => {
                use blackbird_cad::mates::{
                    AssemblyMate, PartInstance, project_orthographic_svg, sheet_metal_flat_length,
                    solve_mates_and_check_interference,
                };
                let gap = num_arg(&args, "gap_m", 0.0)?;
                let angle = num_arg(&args, "bend_angle_deg", 90.0)?;
                let mut parts = vec![
                    PartInstance { name: "Spar".into(), min_local: [-0.5, -0.1, -0.1], max_local: [0.5, 0.1, 0.1], translation: [0.0; 3] },
                    PartInstance { name: "Rib".into(), min_local: [-0.1, -0.1, -0.1], max_local: [0.1, 0.1, 0.1], translation: [0.2, 0.0, 0.0] },
                ];
                let overlaps = solve_mates_and_check_interference(
                    &mut parts,
                    &[AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: gap }],
                );
                // MCP argument contract: a value of the wrong size is an
                // error naming the key, never a quiet clamp to 179 deg.
                let flat = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, angle, 0.4)
                    .map_err(|e| e.to_string())?;
                let svg = project_orthographic_svg(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.2]], &[[0, 1, 2]], "AssemblyDrawing");
                Ok(json!({ "content": [{ "type": "text", "text": json!({
                    "interference_pairs": overlaps,
                    "sheet_metal_flat_length_m": flat,
                    "svg_bytes": svg.len(),
                    "geometry_source": "built-in spar/rib boxes + one triangle for the drawing, not caller geometry",
                }).to_string() }] }))
            }
            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An agent that omits `msh_path` gets a channel answer. The sibling LBM
    /// tool labelled its demo cube; this one returned numbers with nothing saying
    /// the geometry was not the caller's. `input_source` must therefore be in the
    /// payload, and it must name the file when one was given.
    #[test]
    fn cfd_rans_labels_which_geometry_it_solved() {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-rans-src-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"cfd.rans_unstructured","arguments":{"re":1000.0,"iters":3}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        let src = out["input_source"].as_str().unwrap_or("");
        assert!(
            src.contains("built-in") && src.contains("no msh_path"),
            "a demo mesh must say so in the payload, got {src:?}"
        );
        // The numbers are still the real solve's numbers, not a stub.
        assert!(out["cell_count"].as_u64().unwrap_or(0) > 0);

        // With a real mesh file the label names it.
        let msh = blackbird_solvers::unstructured_rans::UnstructuredFluidMesh::generate_channel_msh2(
            8, 4, 2.0, 0.5,
        );
        std::fs::write(dir.join("chan.msh"), msh).unwrap();
        let req = r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"cfd.rans_unstructured","arguments":{"msh_path":"chan.msh","re":1000.0,"iters":3}}}"#;
        let resp = srv.handle_jsonrpc_line(req).unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            out["input_source"].as_str().unwrap_or(""),
            "mesh:chan.msh",
            "a solved file must be named"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mcp_server_submits_and_polls_run_to_completion() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let init = srv.handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#).unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "blackbird-mcp");

        let sub = srv.handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run.submit","arguments":{"scene":{"schema_version":"0.1.0","case_name":"mcp_naca","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}}}}"#
        ).unwrap();
        let sub_text = sub["result"]["content"][0]["text"].as_str().unwrap();
        let sub_json: Value = serde_json::from_str(sub_text).unwrap();
        let task_id = sub_json["task_id"].as_str().unwrap();

        let mut completed = false;
        for _ in 0..50 {
            let st_req = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run.status","arguments":{"task_id":task_id}}}).to_string();
            let st = srv.handle_jsonrpc_line(&st_req).unwrap();
            let st_json: Value = serde_json::from_str(st["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
            if st_json["status"] == "completed" {
                completed = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(completed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tools_list_includes_aircraft_tools() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_tools");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let list = srv.handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#).unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(names.contains(&"aircraft.build"), "tools: {names:?}");
        assert!(names.contains(&"aircraft.list"), "tools: {names:?}");
        assert!(names.contains(&"selection.list"), "tools: {names:?}");
        assert!(names.contains(&"vlm.avl"), "tools: {names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn selection_list_dispatches_on_fixture_scene() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_selection");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"f12_fixture","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"solid_sel","target":{"kind":"physical_group","group":"solid"}},{"name":"ghost_sel","target":{"kind":"aircraft_component","component":"ghost_wing"}}],"material_assignments":[{"selection":"solid_sel","material":"Ti-6Al-4V"}]}"#;
        std::fs::write(dir.join("scene.json"), scene_json).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"selection.list","arguments":{"scene":"scene.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["selections"][0]["name"], "solid_sel");
        assert_eq!(out["selections"][0]["resolved"], true);
        assert_eq!(out["selections"][0]["material"], "Ti-6Al-4V");
        assert_eq!(out["selections"][1]["name"], "ghost_sel");
        assert_eq!(out["selections"][1]["resolved"], false);
        assert!(out["selections"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("ghost_wing"));
        assert_eq!(out["material_assignments"].as_array().unwrap().len(), 1);

        // Absolute paths and `..` escapes are rejected, like the other tools.
        let bad = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"selection.list","arguments":{"scene":"../outside.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&bad).unwrap();
        assert!(resp.get("error").is_some(), "escape must fail: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aircraft_list_dispatches_on_trainer_file() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_aircraft");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Copy the committed trainer assembly into the project dir.
        let trainer = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("aircraft_trainer")
            .join("aircraft.json");
        std::fs::copy(&trainer, dir.join("aircraft.json")).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly_path":"aircraft.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let list: Value = serde_json::from_str(text).unwrap();
        let names: Vec<&str> = list
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "main_wing",
                "fuselage",
                "nacelle_left",
                "nacelle_right",
                "engine_left",
                "engine_right"
            ],
            "components: {names:?}"
        );

        // Absolute paths and `..` escapes are rejected, like script paths.
        let bad = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly_path":"../outside.json"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&bad).unwrap();
        assert!(resp.get("error").is_some(), "escape must fail: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vlm_avl_dispatches_on_reference_file() {
        let dir = std::env::temp_dir().join("blackbird_mcp_test_vlm_avl");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Copy the committed AVL reference wing into the project dir.
        let rect = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("avl_rect_wing")
            .join("rect_wing.avl");
        std::fs::copy(&rect, dir.join("rect_wing.avl")).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vlm.avl","arguments":{"avl_path":"rect_wing.avl","alpha_deg":5.0,"mach":0.0}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&req).unwrap();
        assert!(resp.get("error").is_none(), "response: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let out: Value = serde_json::from_str(text).unwrap();
        assert_eq!(out["solved_surface"], "RectWing");
        assert!(out["vlm"]["cl"].as_f64().unwrap() > 0.0, "out: {out}");
        assert!(out["warnings"].as_array().unwrap().len() == 1, "out: {out}");

        // Absolute paths and `..` escapes are rejected, like script paths.
        let bad = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"vlm.avl","arguments":{"avl_path":"../outside.avl"}}}).to_string();
        let resp = srv.handle_jsonrpc_line(&bad).unwrap();
        assert!(resp.get("error").is_some(), "escape must fail: {resp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tools_that_use_demo_inputs_say_so() {
        let dir = std::env::temp_dir().join("blackbird_mcp_demo_labels");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        // External LBM without a mesh: the payload names the demo cube and the S4 gate status.
        let resp = call(1, "cfd.lbm_external", json!({"res":12,"steps":4}));
        assert!(resp.get("error").is_none(), "lbm_external failed: {resp}");
        let out: Value = serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["input_source"], "built-in demo cube");
        assert!(out["s4_gate_note"].as_str().unwrap().contains("NOT met"));
        // cd is a coefficient for the voxelised body: the reference area must be
        // the body's frontal area, a fraction of the box cross-section.
        let area = out["reference_area_cells"].as_f64().unwrap();
        let grid = out["grid"].as_array().unwrap();
        let box_area = grid[1].as_f64().unwrap() * grid[2].as_f64().unwrap();
        assert!(area > 0.0 && area < 0.1 * box_area, "area {area} vs box {box_area}");

        // The old rectangular counts are refused rather than silently ignored.
        let resp = call(9, "cfd.lbm_external", json!({"nx":12,"steps":2}));
        assert!(resp.get("error").is_some(), "nx must be refused: {resp}");
        assert!(resp["error"]["message"].as_str().unwrap().contains("res"));

        // A mesh path without units is refused: units are never guessed.
        std::fs::write(dir.join("blob.stl"), b"solid x\nendsolid x\n").unwrap();
        let resp = call(2, "cfd.lbm_external", json!({"mesh_path":"blob.stl","res":8,"steps":2}));
        assert!(resp.get("error").is_some(), "missing units must fail: {resp}");
        assert!(resp["error"]["message"].as_str().unwrap().contains("units"));

        // Acoustics: demo excitation is labelled; a caller history needs dt_s.
        let resp = call(3, "multiphysics.acoustics", json!({}));
        let out: Value = serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(out["excitation_source"].as_str().unwrap().contains("demo"));

        let resp = call(4, "multiphysics.acoustics", json!({"force_hist_n":[0.0,1.0,0.0,-1.0,0.0,1.0,0.0,-1.0]}));
        assert!(resp.get("error").is_some(), "history without dt_s must fail: {resp}");

        let resp = call(5, "multiphysics.acoustics", json!({"force_hist_n":[0.0,1.0,0.0,-1.0,0.0,1.0,0.0,-1.0],"dt_s":0.001}));
        assert!(resp.get("error").is_none(), "history with dt_s failed: {resp}");
        let out: Value = serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(out["excitation_source"].as_str().unwrap().contains("caller-supplied"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A string argument that is present but not a string names the key.
    ///
    /// The two `msh_path` / `mesh_path` tools used to treat a wrong-typed path as
    /// *absent* and solve the built-in demo geometry, so `{"mesh_path": 123}`
    /// answered with coefficients for a cube; and the required-path tools said
    /// `missing '<key>'`, which sends the client back with the same wrong value.
    #[test]
    fn string_args_with_the_wrong_type_are_refused_and_name_the_key() {
        let dir = std::env::temp_dir().join("blackbird_mcp_str_arg_types");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        for (id, tool, args, key) in [
            (1, "run.status", json!({"task_id": 7}), "task_id"),
            (2, "run.results", json!({"task_id": true}), "task_id"),
            (3, "run.cancel", json!({"task_id": [1]}), "task_id"),
            (4, "aircraft.build", json!({"assembly_path": 1, "out_dir": "o"}), "assembly_path"),
            (5, "aircraft.build", json!({"assembly_path": "a.json", "out_dir": 2}), "out_dir"),
            (6, "aircraft.list", json!({"assembly_path": 3}), "assembly_path"),
            (7, "selection.list", json!({"scene": 4}), "scene"),
            (8, "vlm.avl", json!({"avl_path": 5}), "avl_path"),
            (9, "cfd.rans_unstructured", json!({"msh_path": 6}), "msh_path"),
            (10, "cfd.lbm_external", json!({"mesh_path": 7, "units": "m"}), "mesh_path"),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
            assert!(
                err.contains("string"),
                "{tool} error must say it wants a string: {err}"
            );
            // And it must not claim the key was absent.
            assert!(
                !err.contains("missing"),
                "{tool} reported a wrong type as missing: {err}"
            );
        }

        // A wrong-typed `units` next to a real mesh path is refused, not defaulted.
        let resp = call(11, "cfd.lbm_external", json!({"mesh_path": "x.stl", "units": 3}));
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("units"), "{err}");
        assert!(err.contains("string"), "{err}");

        // A genuinely absent required argument still says so.
        let resp = call(12, "run.status", json!({}));
        let err = resp["error"]["message"].as_str().unwrap_or("");
        assert!(err.contains("task_id") && err.contains("missing"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `{"alpha_deg": "4"}` used to fall back to the default 4.0 and return a
    /// plausible coefficient. A present key with the wrong type must be an error
    /// naming the key, so a typo cannot masquerade as a solved case.
    #[test]
    fn physics_args_with_the_wrong_type_are_refused() {
        let dir = std::env::temp_dir().join("blackbird_mcp_arg_types");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();
        let call = |id: u32, tool: &str, args: Value| {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            srv.handle_jsonrpc_line(&req).unwrap()
        };

        // A length that is present but not a length is refused, not raised to a
        // minimum: `leg_a.max(0.1)` solved a 0.1 m triangle for a requested
        // 0.05 m one, and `pitch.max(0.01)` spaced a pattern differently from
        // the request.
        for (id, tool, args, key) in [
            (12, "cad.sketch", json!({"leg_a": 0.0}), "leg_a"),
            (13, "cad.sketch", json!({"leg_b": -4.0}), "leg_b"),
            (14, "cad.feature_tree", json!({"pitch_m": 0.0}), "pitch_m"),
            (15, "cad.feature_tree", json!({"pitch_m": -0.25}), "pitch_m"),
            (16, "cad.feature_tree", json!({"pattern_count": 0}), "pattern_count"),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
        }

        // A legitimate fine value is honoured rather than raised to a minimum.
        let ok = call(17, "cad.sketch", json!({"leg_a": 0.05, "leg_b": 0.07}));
        assert!(
            ok.get("error").is_none(),
            "a 0.05 m leg is a valid dimension: {ok}"
        );
        let text = ok["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("0.05") && text.contains("0.07"),
            "the report must describe the requested legs: {text}"
        );

        for (id, tool, args, key) in [
            (1, "cfd.vlm_viscous", json!({"alpha_deg": "4"}), "alpha_deg"),
            (2, "cfd.vlm_viscous", json!({"mach": true}), "mach"),
            (3, "multiphysics.cht", json!({"k_solid": null}), "k_solid"),
            (4, "multiphysics.acoustics", json!({"duct_length_m": [1.0]}), "duct_length_m"),
            (5, "multiphysics.emag", json!({"freq_hz": "400"}), "freq_hz"),
            (6, "multiphysics.fsi", json!({"velocity_m_s": {}}), "velocity_m_s"),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
            assert!(err.contains("number"), "{tool} error must say it wants a number: {err}");
        }

        // Integer arguments follow the same contract: a key that is present but
        // not a non-negative integer is refused by name, never truncated or
        // replaced by the default count.
        for (id, tool, args, key) in [
            (8, "opt.doe_nsga2", json!({"samples": "12"}), "samples"),
            (9, "opt.doe_nsga2", json!({"generations": 2.5}), "generations"),
            (10, "cad.feature_tree", json!({"pattern_count": -3}), "pattern_count"),
            (11, "cfd.lbm_external", json!({"steps": "15"}), "steps"),
        ] {
            let resp = call(id, tool, args);
            let err = resp["error"]["message"]
                .as_str()
                .unwrap_or_else(|| panic!("{tool} accepted a bad {key}: {resp}"));
            assert!(err.contains(key), "{tool} error must name {key}: {err}");
            assert!(
                err.contains("integer"),
                "{tool} error must say it wants an integer: {err}"
            );
        }

        // A wrong-typed *number* is still refused with the number wording.
        let resp = call(12, "cfd.vlm_viscous", json!({"reynolds": "1e6"}));
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reynolds"),
            "reynolds must be named: {resp}"
        );

        // Non-finite numbers are refused too, and a correct call still works and
        // reports the inputs it actually used.
        let resp = call(7, "cfd.vlm_viscous", json!({"alpha_deg": 6.0}));
        assert!(resp.get("error").is_none(), "valid call failed: {resp}");
        let out: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(out["inputs"]["alpha_deg"].as_f64().unwrap(), 6.0);
        assert_eq!(out["inputs"]["mach"].as_f64().unwrap(), 0.45);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_exposes_and_runs_p4_to_p7_tools() {
        let dir = std::env::temp_dir().join("blackbird_mcp_p4_p7_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srv = McpServer::new(dir.clone()).unwrap();

        for (id, tool, args) in [
            (10, "cfd.vlm_viscous", json!({"alpha_deg": 5.0, "mach": 0.45})),
            (11, "multiphysics.cht", json!({"k_solid": 160.0})),
            (12, "opt.doe_nsga2", json!({"samples": 12, "generations": 10})),
            (13, "cad.sketch", json!({"leg_a": 3.0, "leg_b": 4.0})),
            (14, "cad.feature_tree", json!({"pattern_count": 3})),
            (15, "cad.mates", json!({"gap_m": 0.01})),
        ] {
            let req = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool,"arguments":args}}).to_string();
            let resp = srv.handle_jsonrpc_line(&req).unwrap();
            assert!(resp.get("error").is_none(), "tool {tool} failed: {resp}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
