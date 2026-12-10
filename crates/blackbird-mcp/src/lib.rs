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
    Ok(project_root.join(p))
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
        let name = params.get("name").and_then(|n| n.as_str()).ok_or("missing tool name")?;
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        match name {
            "run.submit" => {
                let scene_val = args.get("scene").cloned().ok_or("missing 'scene' argument")?;
                let scene: CaseScene = serde_json::from_value(scene_val).map_err(|e| e.to_string())?;
                let task_id = self.queue.submit(scene, false).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "task_id": task_id, "status": "submitted" }).to_string() }] }))
            }
            "run.status" => {
                let task_id = args.get("task_id").and_then(|s| s.as_str()).ok_or("missing 'task_id'")?;
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "task_id": rec.job_id, "status": rec.status, "progress": rec.progress }).to_string() }] }))
            }
            "run.results" => {
                let task_id = args.get("task_id").and_then(|s| s.as_str()).ok_or("missing 'task_id'")?;
                let rec = self.queue.get(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "receipt": rec.receipt, "results": rec.results }).to_string() }] }))
            }
            "run.cancel" => {
                let task_id = args.get("task_id").and_then(|s| s.as_str()).ok_or("missing 'task_id'")?;
                let cancelled = self.queue.cancel(task_id).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({ "cancelled": cancelled }).to_string() }] }))
            }
            "script.check" => {
                let input: ScriptSourceInput = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let rep = mcp_script_check(&self.project_root, &input)?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&rep).unwrap() }] }))
            }
            "script.run" => {
                let seed = args.get("seed").and_then(|s| s.as_u64()).unwrap_or(0);
                let input: ScriptSourceInput = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let (sub, handle) = mcp_script_run(&self.daemon_cfg, &self.project_root, &input, seed)?;
                let tid = sub.task_id.clone();
                let tasks = self.script_tasks.clone();
                std::thread::spawn(move || {
                    if let Ok(res) = handle.join() {
                        tasks.lock().unwrap().insert(tid, res);
                    }
                });
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&sub).unwrap() }] }))
            }
            "aircraft.build" => {
                let assembly_path = args.get("assembly_path").and_then(|s| s.as_str()).ok_or("missing 'assembly_path'")?;
                let out_dir = args.get("out_dir").and_then(|s| s.as_str()).ok_or("missing 'out_dir'")?;
                let rep = mcp_aircraft_build(&self.project_root, assembly_path, out_dir)?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&rep).unwrap() }] }))
            }
            "aircraft.list" => {
                let assembly_path = args.get("assembly_path").and_then(|s| s.as_str()).ok_or("missing 'assembly_path'")?;
                let list = mcp_aircraft_list(&self.project_root, assembly_path)?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&list).unwrap() }] }))
            }
            "selection.list" => {
                let scene_path = args.get("scene").and_then(|s| s.as_str()).ok_or("missing 'scene'")?;
                let list = mcp_selection_list(&self.project_root, scene_path)?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&list).unwrap() }] }))
            }
            "vlm.avl" => {
                let avl_path = args.get("avl_path").and_then(|s| s.as_str()).ok_or("missing 'avl_path'")?;
                let alpha = args.get("alpha_deg").and_then(|a| a.as_f64()).unwrap_or(5.0);
                let mach = args.get("mach").and_then(|m| m.as_f64()).unwrap_or(0.0);
                let out = mcp_vlm_avl(&self.project_root, avl_path, alpha, mach)?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&out).unwrap() }] }))
            }
            "cfd.rans_unstructured" => {
                use blackbird_solvers::rans::RansModel;
                use blackbird_solvers::unstructured_rans::{
                    UnstructuredFluidMesh, UnstructuredRansConfig, solve_unstructured_rans,
                };
                let msh_str = match args.get("msh_path").and_then(|s| s.as_str()) {
                    Some(rel) => {
                        let p = resolve_project_script_path(&self.project_root, rel)?;
                        std::fs::read_to_string(&p).map_err(|e| format!("failed to read '{}': {e}", p.display()))?
                    }
                    None => UnstructuredFluidMesh::generate_channel_msh2(16, 8, 2.0, 0.5),
                };
                let re = args.get("re").and_then(|v| v.as_f64()).unwrap_or(1e5);
                let iters = args.get("iters").and_then(|v| v.as_u64()).unwrap_or(25) as usize;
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
                    },
                )
                .map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&res).unwrap() }] }))
            }
            "cfd.lbm_external" => {
                use blackbird_gpu::external_lbm::{solve_external_lbm_3d, voxelize_mesh_to_grid};
                let nx = args.get("nx").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
                let ny = args.get("ny").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
                let nz = args.get("nz").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
                let re = args.get("re").and_then(|v| v.as_f64()).unwrap_or(1000.0);
                let steps = args.get("steps").and_then(|v| v.as_u64()).unwrap_or(15) as usize;
                let pos = [
                    [0.4, 0.35, 0.35], [0.6, 0.35, 0.35], [0.6, 0.65, 0.35], [0.4, 0.65, 0.35],
                    [0.4, 0.35, 0.65], [0.6, 0.35, 0.65], [0.6, 0.65, 0.65], [0.4, 0.65, 0.65],
                ];
                let tris = [
                    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                    [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                    [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
                ];
                let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0; 3], [1.0; 3], nx, ny, nz);
                let res = solve_external_lbm_3d(&grid, 0.05, re, (ny as f64) * 0.25, (ny * nz) as f64 * 0.06, steps)
                    .map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&res).unwrap() }] }))
            }
            "cfd.vlm_viscous" => {
                use blackbird_solvers::vlm::{VlmWingConfig, solve_vlm_viscous_wing};
                let span_m = args.get("span_m").and_then(|v| v.as_f64()).unwrap_or(8.0);
                let chord_m = args.get("chord_m").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let alpha_deg = args.get("alpha_deg").and_then(|v| v.as_f64()).unwrap_or(4.0);
                let mach = args.get("mach").and_then(|v| v.as_f64()).unwrap_or(0.45);
                let re = args.get("reynolds").and_then(|v| v.as_f64()).unwrap_or(3e6);
                let tc = args.get("thickness_ratio").and_then(|v| v.as_f64()).unwrap_or(0.12);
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
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&res).unwrap() }] }))
            }
            "multiphysics.cht" => {
                use blackbird_solvers::cht::{ChtConfig, solve_conjugate_heat_transfer};
                let res = solve_conjugate_heat_transfer(&ChtConfig {
                    wall_thickness_m: 0.01,
                    k_solid_w_mk: args.get("k_solid").and_then(|v| v.as_f64()).unwrap_or(160.0),
                    h_conv_w_m2k: args.get("h_conv").and_then(|v| v.as_f64()).unwrap_or(450.0),
                    t_base_k: args.get("t_base").and_then(|v| v.as_f64()).unwrap_or(450.0),
                    t_fluid_inf_k: args.get("t_inf").and_then(|v| v.as_f64()).unwrap_or(300.0),
                    n_solid_cells: 24,
                });
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&res).unwrap() }] }))
            }
            "multiphysics.acoustics" => {
                use blackbird_solvers::acoustics::{solve_fwh_compact_dipole, solve_helmholtz_duct_modes_hz};
                let duct_l = args.get("duct_length_m").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let c_s = args.get("c_sound_m_s").and_then(|v| v.as_f64()).unwrap_or(343.0);
                let f_hist: Vec<f64> = (0..64)
                    .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin())
                    .collect();
                let fwh = solve_fwh_compact_dipole(&f_hist, 1e-3, [0.0, 0.0, 10.0], c_s);
                let modes = solve_helmholtz_duct_modes_hz(duct_l, c_s, 40);
                Ok(json!({ "content": [{ "type": "text", "text": json!({"fwh": fwh, "helmholtz_modes_hz": modes}).to_string() }] }))
            }
            "multiphysics.emag" => {
                use blackbird_emag::{eddy_current_skin_depth_and_loss, solve_magnetostatics_2d};
                let freq = args.get("freq_hz").and_then(|v| v.as_f64()).unwrap_or(400.0);
                let jz = args.get("jz").and_then(|v| v.as_f64()).unwrap_or(1e6);
                let (delta_m, p_eddy) = eddy_current_skin_depth_and_loss(freq, 1000.0, 2.0e6, 1.2, 0.00035);
                let emag = solve_magnetostatics_2d(
                    &[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [0.05, 0.05]],
                    &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
                    &[1.0; 4],
                    &[jz; 4],
                    &[true, true, true, true, false],
                )
                .map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({"magnetostatics": emag, "skin_depth_m": delta_m, "eddy_loss_w_m3": p_eddy}).to_string() }] }))
            }
            "multiphysics.fsi" => {
                use blackbird_live::fsi::{AeroelasticConfig, solve_typical_section_flutter};
                let u_max = args.get("velocity_m_s").and_then(|v| v.as_f64()).unwrap_or(25.0);
                let n_speeds = args.get("n_speeds").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
                let res = solve_typical_section_flutter(&AeroelasticConfig::default(), u_max, n_speeds);
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&res).unwrap() }] }))
            }
            "opt.doe_nsga2" => {
                use blackbird_opt::{RbfSurrogate, latin_hypercube_sample, nsga2_minimize};
                let samples = args.get("samples").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
                let gens = args.get("generations").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
                let bounds = [(0.0, 1.0), (0.0, 1.0)];
                let x = latin_hypercube_sample(&bounds, samples, 42);
                let y: Vec<f64> = x.iter().map(|v| (v[0] - 0.3).powi(2) + (v[1] - 0.7).powi(2)).collect();
                let rbf = RbfSurrogate::fit(&x, &y, 0.5);
                let pareto = nsga2_minimize(&bounds, 24, gens, 7, |v| {
                    vec![v[0].powi(2) + v[1].powi(2), (v[0] - 1.0).powi(2) + v[1].powi(2)]
                });
                let front0: Vec<_> = pareto.into_iter().filter(|i| i.rank == 0).collect();
                Ok(json!({ "content": [{ "type": "text", "text": json!({"lhs_samples": x.len(), "rbf_pred_at_opt": rbf.predict(&[0.3, 0.7]), "pareto_front_0": front0}).to_string() }] }))
            }
            "cluster.inventory" => {
                let inv = blackbird_cluster::probe_multi_gpu_inventory();
                Ok(json!({ "content": [{ "type": "text", "text": serde_json::to_string(&inv).unwrap() }] }))
            }
            "cad.sketch" => {
                use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
                let leg_a = args.get("leg_a").and_then(|v| v.as_f64()).unwrap_or(3.0);
                let leg_b = args.get("leg_b").and_then(|v| v.as_f64()).unwrap_or(4.0);
                let mut sk = Sketch2d {
                    points: vec![
                        SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                        SketchPoint { id: 1, x: leg_a * 0.9, y: 0.15, fixed: false },
                        SketchPoint { id: 2, x: 0.2, y: leg_b * 1.1, fixed: false },
                    ],
                    constraints: vec![
                        SketchConstraint::Horizontal { a: 0, b: 1 },
                        SketchConstraint::Vertical { a: 0, b: 2 },
                        SketchConstraint::Distance { a: 0, b: 1, dist: leg_a.max(0.1) },
                        SketchConstraint::Distance { a: 0, b: 2, dist: leg_b.max(0.1) },
                    ],
                };
                let rep = sk.solve(40, 1e-9).map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({"report": rep, "points": sk.points}).to_string() }] }))
            }
            "cad.feature_tree" => {
                use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
                let count = args.get("pattern_count").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                let pitch = args.get("pitch_m").and_then(|v| v.as_f64()).unwrap_or(0.25);
                let mut tree = FeatureTree::default();
                tree.features.push(FeatureNode {
                    id: "BaseExtrude".into(),
                    suppressed: false,
                    op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.2, depth_m: 0.5 },
                });
                tree.features.push(FeatureNode {
                    id: "RibPattern".into(),
                    suppressed: false,
                    op: FeatureOp::LinearPattern { count: count.max(1), spacing_x_m: pitch.max(0.01) },
                });
                let body = tree.evaluate().map_err(|e| e.to_string())?;
                Ok(json!({ "content": [{ "type": "text", "text": json!({"active_feature_count": body.active_feature_count, "vertex_count": body.positions.len(), "triangle_count": body.triangles.len()}).to_string() }] }))
            }
            "cad.mates" => {
                use blackbird_cad::mates::{
                    AssemblyMate, PartInstance, project_orthographic_svg, sheet_metal_flat_length,
                    solve_mates_and_check_interference,
                };
                let gap = args.get("gap_m").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let angle = args.get("bend_angle_deg").and_then(|v| v.as_f64()).unwrap_or(90.0);
                let mut parts = vec![
                    PartInstance { name: "Spar".into(), min_local: [-0.5, -0.1, -0.1], max_local: [0.5, 0.1, 0.1], translation: [0.0; 3] },
                    PartInstance { name: "Rib".into(), min_local: [-0.1, -0.1, -0.1], max_local: [0.1, 0.1, 0.1], translation: [0.2, 0.0, 0.0] },
                ];
                let overlaps = solve_mates_and_check_interference(
                    &mut parts,
                    &[AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: gap }],
                );
                let flat = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, angle.clamp(1.0, 179.0), 0.4);
                let svg = project_orthographic_svg(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.2]], &[[0, 1, 2]], "AssemblyDrawing");
                Ok(json!({ "content": [{ "type": "text", "text": json!({"interference_pairs": overlaps, "sheet_metal_flat_length_m": flat, "svg_bytes": svg.len()}).to_string() }] }))
            }
            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
