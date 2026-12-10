//! Headless CLI (`blackbird`) for Project Blackbird.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use blackbird_cad::{
    BrepEditOp, CadUnits, FuselageParams, NacelleParams, RepairOptions, StepConverter, WingParams,
    build_aircraft, build_and_write_body, edit_brep_external, import_step_external,
    load_and_repair_mesh, load_and_validate_mesh,
};
use blackbird_core::scene::sha256_hex;
use blackbird_core::{
    load_reference_manifest, preflight, selection_list_json, validate_reference_library,
    AircraftAssembly, Airfoil, CaseScene, HardwareTier, MaterialAssignment, NamedSelection,
    Preferences, Project, SelectionTarget, VerifyGroup,
};
use blackbird_gpu::{probe_gpu, tier_banner, validate_lattice_budget};
use blackbird_live::cylinder::CylinderLiveStepper;
use blackbird_live::verify::run_live_verification;
use blackbird_live::{LiveFieldSnapshot, LiveStepper};
use blackbird_script::{ScriptConfig, check_script, format_script, run_script};
use blackbird_solvers::{
    run_airfoil_gates, run_canonical_verification, run_scene, run_scene_verification,
    solve_airfoil_2d, NeuralFoilPrediction, NeuralFoilSurrogate, Panel2dConfig, Panel2dResult,
};
use blackbird_structures::{
    MeshReceipt, StructScene, generate_mesh, load_gmsh_msh2, load_material, physical_groups_of,
    preflight_struct_scene, run_struct_scene, run_structures_verification,
    buckling::run_linear_buckling,
    fatigue::{FatigueScene, run_fatigue_analysis},
    fracture::{FractureScene, run_fracture_analysis},
    optimize::run_simp_mbb_2d,
    thermal::{ThermalScene, run_modal_analysis, run_thermal_analysis},
};
use clap::{Parser, Subcommand};
use serde::Serialize;

#[derive(Parser)]
#[command(name = "blackbird", version, about = "Blackbird headless physics simulator")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a scene JSON file or a Rune (.rn) driver script
    Run {
        /// Path to case.blackbird.json or script.rn
        case_file: PathBuf,
        /// Optional initial scene JSON when running a .rn script
        #[arg(long)]
        scene: Option<PathBuf>,
        /// Deterministic seed override (default 0)
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Emit single-line JSON progress events on stderr
        #[arg(long)]
        progress: bool,
    },
    /// Rune scripting utilities (admission check, formatter)
    Script {
        #[command(subcommand)]
        action: ScriptCommands,
    },
    /// Run an angle-of-attack polar sweep for an airfoil
    Polar {
        /// NACA 4-digit code (e.g. 0012, 2412) or path to UIUC .dat file
        #[arg(long)]
        airfoil: String,
        #[arg(long, default_value_t = 1_000_000.0)]
        re: f64,
        #[arg(long, default_value_t = 0.0)]
        mach: f64,
        #[arg(long, default_value_t = 9.0)]
        ncrit: f64,
        #[arg(long, default_value_t = -4.0)]
        alpha_start: f64,
        #[arg(long, default_value_t = 10.0)]
        alpha_end: f64,
        #[arg(long, default_value_t = 2.0)]
        alpha_step: f64,
    },
    /// Scene operations
    Scene {
        #[command(subcommand)]
        action: SceneCommands,
    },
    /// Project save/load (.blackbird.json)
    Project {
        #[command(subcommand)]
        action: ProjectCommands,
    },
    /// Read or change persisted preferences
    Prefs {
        #[command(subcommand)]
        action: PrefsCommands,
    },
    /// Materials library: list and show built-in materials
    Materials {
        #[command(subcommand)]
        action: MaterialsCommands,
    },
    /// Reference-numbers library: list the manifest entries
    Reference {
        #[command(subcommand)]
        action: ReferenceCommands,
    },
    /// CAD validation operations
    Cad {
        #[command(subcommand)]
        action: CadCommands,
    },
    /// Aircraft component model: build, list, and test a named
    /// parametric assembly (F10)
    Aircraft {
        #[command(subcommand)]
        action: AircraftCommands,
    },
    /// Mesh contract: generate, inspect, and validate a Gmsh .msh
    /// from a scene mesh spec (F11)
    Mesh {
        #[command(subcommand)]
        action: MeshCommands,
    },
    /// Named selections: list, add, and remove geometry selections (F12)
    Selection {
        #[command(subcommand)]
        action: SelectionCommands,
    },
    /// Probe GPU adapter limits and test the 5.0 GB VRAM governor
    GpuInfo {
        /// Optional lattice dimensions Nx,Ny,Nz to check against the 5.0 GB VRAM budget
        #[arg(long)]
        check_dims: Option<String>,
        #[arg(long, default_value_t = 55)]
        bytes_per_cell: u64,
    },
    /// Detect the hardware tier and print the one-line banner
    Tier,
    /// Import real weather from Open-Meteo and freeze to data/ with provenance
    Weather {
        #[arg(long)]
        lat: f64,
        #[arg(long)]
        lon: f64,
        #[arg(long, default_value = "data")]
        out_dir: PathBuf,
    },
    /// Run 3D horseshoe VLM wing analysis (with optional ground effect).
    /// `--avl <file>` imports an AVL geometry file instead of the
    /// rectangular wing built from `--span`/`--chord` (F8).
    Vlm {
        /// Import an AVL `.avl` geometry file; conflicts with --span/--chord
        #[arg(long, conflicts_with_all = ["span", "chord"])]
        avl: Option<PathBuf>,
        #[arg(long)]
        span: Option<f64>,
        #[arg(long)]
        chord: Option<f64>,
        #[arg(long, default_value_t = 5.0)]
        alpha: f64,
        #[arg(long, default_value_t = 0.0)]
        mach: f64,
        #[arg(long)]
        ground_height: Option<f64>,
    },
    /// Run propeller BEMT + actuator-disk propwash superposition on VLM wing
    Propwash {
        #[arg(long, default_value_t = 4500.0)]
        rpm: f64,
        #[arg(long, default_value_t = 25.0)]
        airspeed: f64,
    },
    /// Run D3Q19 GPU LBM benchmark and report measured MLUPS
    LbmBench {
        #[arg(long, default_value_t = 128)]
        dim: u32,
        #[arg(long, default_value_t = 40)]
        steps: u32,
        /// Collision operator: srt (default) or trt (magic parameter 3/16)
        #[arg(long, default_value = "srt")]
        collision: String,
        /// Force FP32 storage even when FP16 is supported (FP16-vs-FP32 gate)
        #[arg(long)]
        force_fp32: bool,
    },
    /// Job 3 GPU proofs: field readback FP16-vs-FP32, TRT Poiseuille vs analytic,
    /// periodic pipe + volume force, and velocity-inlet / pressure-outlet duct
    LbmCases {},
    /// Job 4 proofs: sphere/cylinder drag vs published refs, Stokes sphere,
    /// torque + SI units, and rotating-body re-voxelisation stability
    LbmJob4 {},
    /// Job 5 proofs: tracers in analytic flow, settling sphere vs Stokes,
    /// neutral buoyancy, two-way momentum balance, Q/streamline data
    LbmJob5 {},
    /// Job 6 proofs: VRAM governor arithmetic, largest-fit cubic lattice,
    /// and over-limit refusal on the live GPU budget (no kernel runs)
    LbmJob6 {},
    /// Job 7 proofs: GPU voxelizer vs CPU, marching-cubes surface of a
    /// solid sphere (volume/area), and Q-field iso-surface data
    LbmJob7 {},
    /// Job 8 proofs: LBM checkpoint/restart. A run split at step k
    /// (save state, restore, continue) must match one continuous run
    /// bit for bit, at even and odd split points, FP32 and FP16
    LbmJob8 {},
    /// Job 9 proofs: slab halo exchange vs serial diffusion, multi-GPU
    /// adapter inventory, and VTK field export round trip
    LbmJob9 {},
    /// Job 10 truth sweep: re-label all 39 parity rows by measured
    /// results (cheap gates re-run here; GPU gates named, not re-run)
    Truth {},
    /// Build a real drone or airplane: validated parts, one GLB with
    /// names and materials, one STL per part, mass report JSON
    Vehicle {
        /// drone or airplane
        kind: String,
        /// Output directory for model.glb, part STLs, mass_report.json
        out_dir: PathBuf,
        /// Materials directory; defaults to "materials" in current dir
        #[arg(long)]
        materials_dir: Option<PathBuf>,
        /// JSON file with model numbers; defaults are used when omitted
        #[arg(long)]
        params: Option<PathBuf>,
    },
    /// Run unsteady pitch + Dryden gust + Leishman-Beddoes dynamic-stall simulation
    Unsteady {
        #[arg(long, default_value_t = 0.10)]
        k: f64,
    },
    /// Structural FEA, modal, thermal, buckling, fatigue, fracture, and optimization
    Struct {
        #[command(subcommand)]
        action: StructCommands,
    },
    /// Run the 6 demo-eligible CPU solvers with tier detection and progress events
    Demo {
        /// Emit single-line JSON progress events on stderr
        #[arg(long)]
        progress: bool,
    },
    /// Emit a single Phase 1 closing JSON report covering tier, 2D realism, progress events, demo, and verify
    Report,
    /// Run Phase 0 canonical and airfoil verification gates
    Verify {
        /// Comma-separated verify groups to run (default: all groups)
        #[arg(long)]
        group: Option<String>,
        /// List the verify groups and exit without running anything
        #[arg(long)]
        list_groups: bool,
    },
    /// Step a live solver headlessly and print one JSON frame per step
    Live {
        #[command(subcommand)]
        action: LiveCommands,
    },
    /// Phase P4 CFD parity solvers (unstructured Gmsh RANS, external GPU LBM, viscous VLM)
    Cfd {
        #[command(subcommand)]
        action: CfdCommands,
    },
    /// Phase P6 Multiphysics solvers (CHT, FWH/Helmholtz acoustics, Maxwell EMAG, 2-way FSI)
    Multiphysics {
        #[command(subcommand)]
        action: MultiphysicsCommands,
    },
    /// Phase P6.5 Parametric DOE & Multi-Objective Optimization
    Opt {
        #[command(subcommand)]
        action: OptCommands,
    },
    /// Phase P5 Distributed Cluster & Multi-GPU tools
    Cluster {
        #[command(subcommand)]
        action: ClusterCommands,
    },
}

#[derive(Subcommand)]
enum CfdCommands {
    /// Run unstructured Gmsh .msh v2 FVM RANS (or built-in channel if --msh is omitted)
    RansUnstructured {
        #[arg(long)]
        msh: Option<PathBuf>,
        #[arg(long, default_value_t = 1e5)]
        re: f64,
        #[arg(long, default_value_t = 25)]
        iters: usize,
        #[arg(long)]
        vtk_out: Option<PathBuf>,
    },
    /// Run 3D GPU external-flow D3Q19 LBM with Bouzidi walls and Smagorinsky LES
    LbmExternal {
        #[arg(long)]
        stl: Option<PathBuf>,
        #[arg(long, default_value_t = 32)]
        nx: usize,
        #[arg(long, default_value_t = 20)]
        ny: usize,
        #[arg(long, default_value_t = 20)]
        nz: usize,
        #[arg(long, default_value_t = 1000.0)]
        re: f64,
        #[arg(long, default_value_t = 30)]
        steps: usize,
    },
    /// Run compressible + viscous-coupled 3D VLM wing polar point
    VlmViscous {
        #[arg(long, default_value_t = 8.0)]
        span: f64,
        #[arg(long, default_value_t = 1.0)]
        chord: f64,
        #[arg(long, default_value_t = 4.0)]
        alpha: f64,
        #[arg(long, default_value_t = 0.45)]
        mach: f64,
        #[arg(long, default_value_t = 3e6)]
        re: f64,
        #[arg(long, default_value_t = 0.12)]
        tc: f64,
    },
}

#[derive(Subcommand)]
enum MultiphysicsCommands {
    /// Run 1D/2D coupled Conjugate Heat Transfer (CHT)
    Cht {
        #[arg(long, default_value_t = 160.0)]
        k_solid: f64,
        #[arg(long, default_value_t = 450.0)]
        h_conv: f64,
        #[arg(long, default_value_t = 450.0)]
        t_base: f64,
        #[arg(long, default_value_t = 300.0)]
        t_inf: f64,
    },
    /// Run FWH compact-dipole far-field noise + Helmholtz duct modes
    Acoustics {
        #[arg(long, default_value_t = 1.0)]
        duct_length: f64,
        #[arg(long, default_value_t = 343.0)]
        c_sound: f64,
    },
    /// Run 2D Maxwell-FEM magnetostatics + eddy-current skin depth
    Emag {
        #[arg(long, default_value_t = 400.0)]
        freq_hz: f64,
        #[arg(long, default_value_t = 1e6)]
        jz: f64,
    },
    /// Run 2-way coupled aeroelastic FSI stepper
    Fsi {
        #[arg(long, default_value_t = 25.0)]
        velocity: f64,
        #[arg(long, default_value_t = 20)]
        steps: usize,
    },
}

#[derive(Subcommand)]
enum OptCommands {
    /// Run Latin Hypercube DOE + RBF surrogate + NSGA-II multi-objective Pareto optimization
    DoeNsga2 {
        #[arg(long, default_value_t = 16)]
        samples: usize,
        #[arg(long, default_value_t = 20)]
        generations: usize,
    },
}

#[derive(Subcommand)]
enum ClusterCommands {
    /// Probe multi-GPU adapter inventory
    Inventory,
    /// Partition an LBM domain into X-slabs across N ranks
    Partition {
        #[arg(long, default_value_t = 256)]
        nx: usize,
        #[arg(long, default_value_t = 128)]
        ny: usize,
        #[arg(long, default_value_t = 128)]
        nz: usize,
        #[arg(long, default_value_t = 4)]
        ranks: usize,
    },
}

#[derive(Subcommand)]
enum LiveCommands {
    /// Step the live Re=100 cylinder LBM stepper and print tracer frames
    Cylinder {
        /// Number of frames to step (clamped to 1..=10)
        #[arg(long, default_value_t = 3)]
        frames: usize,
    },
}

#[derive(Subcommand)]
enum StructCommands {
    /// Run a structural FEA scene JSON file
    Run { scene_file: PathBuf },
    /// Validate a structural FEA scene JSON file via preflight
    Validate { scene_file: PathBuf },
    /// Run modal natural-frequency analysis on a structural scene JSON
    Modal {
        scene_file: PathBuf,
        #[arg(long, default_value_t = 6)]
        modes: usize,
    },
    /// Run steady-state or transient thermal conduction on a thermal scene JSON
    Thermal { scene_file: PathBuf },
    /// Run linear eigenvalue buckling analysis on a structural scene JSON
    Buckling {
        scene_file: PathBuf,
        #[arg(long, default_value_t = 4)]
        modes: usize,
    },
    /// Run S-N + rainflow fatigue life analysis on a fatigue scene JSON
    Fatigue { scene_file: PathBuf },
    /// Run fracture mechanics (K_I, J-integral, Paris growth) on a fracture scene JSON
    Fracture { scene_file: PathBuf },
    /// Run 2D SIMP MBB topology optimization
    Optimize {
        #[arg(long, default_value_t = 18)]
        nx: usize,
        #[arg(long, default_value_t = 6)]
        ny: usize,
        #[arg(long, default_value_t = 0.5)]
        vol_frac: f64,
    },
}

#[derive(Subcommand)]
enum SceneCommands {
    Validate { case_file: PathBuf },
}

#[derive(Subcommand)]
enum ProjectCommands {
    /// Build a project from a scene file and write it
    Save {
        /// Output project file (.blackbird.json)
        project_file: PathBuf,
        /// Scene JSON to embed in the project
        #[arg(long)]
        scene: PathBuf,
        /// Project name; defaults to the scene's case_name
        #[arg(long)]
        name: Option<String>,
    },
    /// Validate a project file and print its summary
    Load { project_file: PathBuf },
}

#[derive(Subcommand)]
enum MaterialsCommands {
    /// List every built-in material as a pretty JSON array, sorted by name
    List {
        /// Materials directory; defaults to "materials" relative to the current directory
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Show one material record as pretty JSON
    Show {
        /// Material name (e.g. "Al 7075-T6") or file stem (e.g. al_7075_t6)
        name: String,
        /// Materials directory; defaults to "materials" relative to the current directory
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ReferenceCommands {
    /// List every reference-library entry as pretty JSON
    List,
}

#[derive(Subcommand)]
enum PrefsCommands {
    /// Print the effective preferences plus the preferences file path
    Show,
    /// Set one preference key to a value and save
    Set {
        /// Preference key: units, default_colormap, default_live_mode,
        /// default_project_dir, log_verbosity
        key: String,
        /// New value for the key
        value: String,
    },
}

#[derive(Subcommand)]
enum CadCommands {
    Validate {
        mesh_file: PathBuf,
        #[arg(long)]
        units: String,
        /// Apply small mesh repairs; each one is listed in the report
        #[arg(long)]
        repair: bool,
        /// Repair with a wider hole limit (32 boundary edges)
        #[arg(long)]
        repair_all: bool,
    },
    /// Build a parametric body (wing, fuselage, or nacelle) from
    /// numbers, validate it, and write STL plus a validation report
    Build {
        /// Body kind: wing, fuselage, or nacelle
        kind: String,
        /// Output STL path
        out_file: PathBuf,
        /// JSON file with the body numbers; defaults are used when omitted
        #[arg(long)]
        params: Option<PathBuf>,
    },
    /// Import a STEP AP203/AP214/AP242 file via external FreeCAD or Gmsh CLI
    ImportStep {
        step_file: PathBuf,
        #[arg(long)]
        units: String,
        #[arg(long, default_value = "freecad")]
        tool: String,
        #[arg(long)]
        out_stl: Option<PathBuf>,
    },
    /// Edit a STEP B-rep model via external FreeCAD CLI (fillet, chamfer, shell, union, cut)
    Edit {
        in_step: PathBuf,
        out_step: PathBuf,
        #[arg(long)]
        op: String,
        #[arg(long, default_value_t = 0.005)]
        value: f64,
        #[arg(long)]
        tool_step: Option<String>,
    },
    /// Solve a 2D parametric constraint sketch
    Sketch {
        #[arg(long, default_value_t = 3.0)]
        leg_a: f64,
        #[arg(long, default_value_t = 4.0)]
        leg_b: f64,
    },
    /// Evaluate a parametric SolidWorks-style feature tree (optionally export STL)
    FeatureTree {
        #[arg(long, default_value_t = 4)]
        pattern_count: usize,
        #[arg(long, default_value_t = 0.25)]
        pitch: f64,
        #[arg(long)]
        stl_out: Option<PathBuf>,
    },
    /// Solve 3D assembly mates, interference, sheet metal bend allowance, and 2D SVG drawing
    Mates {
        #[arg(long, default_value_t = 0.0)]
        gap: f64,
        #[arg(long, default_value_t = 90.0)]
        bend_angle: f64,
        #[arg(long)]
        svg_out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum AircraftCommands {
    /// Build every component of an assembly into validated STL meshes
    /// plus aircraft.build.json, resolving each component's material
    /// to a mass (a missing material fails, naming the component)
    Build {
        /// Standalone assembly JSON or a scene JSON with an `aircraft` field
        input: PathBuf,
        /// Output directory for the STL meshes and aircraft.build.json
        out_dir: PathBuf,
        /// Materials directory; defaults to "materials" relative to the current directory
        #[arg(long)]
        materials_dir: Option<PathBuf>,
    },
    /// List the components of an assembly by name, with kind, material, and params
    List {
        /// Standalone assembly JSON or a scene JSON with an `aircraft` field
        input: PathBuf,
    },
    /// Run a scene JSON (with an embedded aircraft) through run_scene
    /// and print the receipt + headlines
    Test {
        /// Scene JSON file (must carry an `aircraft` field for assembly-derived runs)
        scene_file: PathBuf,
    },
}

#[derive(Subcommand)]
enum MeshCommands {
    /// Generate case.geo + case.msh from a scene's `mesh` spec via
    /// external Gmsh and print the MeshReceipt as pretty JSON
    Generate {
        /// Scene JSON file carrying a `mesh` field
        #[arg(long)]
        scene: PathBuf,
        /// Output directory for case.geo and case.msh
        #[arg(long)]
        out: PathBuf,
    },
    /// Parse a Gmsh .msh (v2.2) file and print node/element counts
    /// plus physical groups as pretty JSON
    Info {
        /// Path to the .msh file
        file: PathBuf,
    },
    /// Exit 0 iff the .msh file parses and is non-empty (nodes > 0,
    /// elements > 0); else a named error on stderr and non-zero exit
    Validate {
        /// Path to the .msh file
        file: PathBuf,
    },
}

#[derive(Subcommand)]
enum SelectionCommands {
    /// List the named selections of a scene with resolved flags
    /// (read-only: dangling references are listed, not failed on)
    List {
        /// Scene JSON file
        scene_file: PathBuf,
    },
    /// Add a named selection (and, with --material, a material
    /// assignment for it); writes the scene back in place and never
    /// writes a scene that fails preflight
    Add {
        /// Scene JSON file (written back in place)
        scene_file: PathBuf,
        /// Selection name (must be unique in the scene)
        #[arg(long)]
        name: String,
        /// Target a Gmsh physical group declared in the scene's mesh
        #[arg(long, conflicts_with = "target_component")]
        target_group: Option<String>,
        /// Target an aircraft component by name
        #[arg(long, conflicts_with = "target_group")]
        target_component: Option<String>,
        /// Materials-DB name to assign to the new selection
        #[arg(long)]
        material: Option<String>,
    },
    /// Remove a named selection and any material assignment
    /// referencing it; writes the scene back in place
    Remove {
        /// Scene JSON file (written back in place)
        scene_file: PathBuf,
        /// Selection name to remove
        #[arg(long)]
        name: String,
    },
}

#[derive(Subcommand)]
enum ScriptCommands {
    /// Parse and validate a Rune script without executing it
    Check { script_file: PathBuf },
    /// Format a Rune script using Rune's built-in formatter
    Fmt {
        script_file: PathBuf,
        #[arg(long)]
        check: bool,
    },
}

#[derive(Serialize)]
struct PolarPoint {
    panel_2d: Panel2dResult,
    neuralfoil: NeuralFoilPrediction,
}

#[derive(Serialize)]
struct PolarOutput {
    airfoil: String,
    reynolds: f64,
    mach: f64,
    results_hash: String,
    elapsed_ms: u128,
    points: Vec<PolarPoint>,
}

fn load_airfoil_from_spec(spec: &str, base_dir: Option<&Path>) -> Result<Airfoil> {
    if spec.len() == 4 && spec.chars().all(|c| c.is_ascii_digit()) {
        Ok(Airfoil::naca4(spec, 65)?)
    } else {
        let p = match base_dir {
            Some(dir) if Path::new(spec).is_relative() => dir.join(spec),
            _ => PathBuf::from(spec),
        };
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("reading UIUC .dat file {}", p.display()))?;
        Ok(Airfoil::from_uiuc_dat(&raw)?)
    }
}

/// Analytic plane-Poiseuille profile for D3Q19 with half-way walls:
/// u(y) = u_max * 4 * yn * (1-yn), yn = (j-0.5)/(ny-2) for fluid rows.
/// u_max from the discrete body force: u_max = Fx*(H^2)/(8*nu), H = ny-2.
fn lbm_job5_report() -> Result<serde_json::Value> {
    use blackbird_gpu::job5_particles::{
        CoupledParticle, Tracer, q_criterion_2d, q_isosurface_cells, run_neutral_buoyancy_case,
        run_settling_case, streamline,
    };
    let mut report = serde_json::json!({});

    // Case T1: passive tracers in the Job 3 pipe field (analytic parabola).
    // The pipe run gives ux_by_y; tracers ride that profile in one slice.
    {
        let (nx, ny, nz, steps) = (24u32, 21u32, 4u32, 3000u32);
        let mut case = blackbird_gpu::LbmCase::new(
            nx,
            ny,
            nz,
            steps,
            blackbird_gpu::LbmCase::channel_flags(nx, ny, nz),
        );
        case.omega = 1.2;
        case.body_fx = 1e-6;
        case.force_fp32 = true;
        let (res, _f) = blackbird_gpu::run_lbm_case(&case)?;
        // nu = (tau - 1/2)/3 with tau = 1/omega = 0.833, so nu = 0.111.
        let nu: f64 = (1.0 / 1.2 - 0.5) / 3.0;
        let hgt = (ny - 2) as f64;
        let umax_th = 1e-6 * hgt * hgt / (8.0 * nu);
        // Build a 2D ux field from the measured profile (y rows), uy = 0.
        let (fnx, fny) = (nx as usize, ny as usize);
        let mut ux = vec![0.0_f64; fnx * fny];
        let uy = vec![0.0_f64; fnx * fny];
        for y in 0..fny {
            for x in 0..fnx {
                ux[y * fnx + x] = res.ux_by_y[y];
            }
        }
        // Analytic profile for error measurement.
        let mut max_rel = 0.0_f64;
        let mut tend_err = Vec::new();
        for y0 in [5.0_f64, 10.0, 15.0] {
            let mut t = Tracer::new(0.0, y0);
            let travel = 1000u32;
            for _ in 0..travel {
                t.step_rk2(&ux, &uy, fnx, fny, 1.0);
            }
            let yn = (y0 - 0.5) / (ny as f64 - 2.0);
            let _u_th = 4.0 * umax_th * yn * (1.0 - yn);
            let u_meas = res.ux_by_y[y0 as usize];
            let expected = (u_meas * travel as f64).rem_euclid(fnx as f64);
            let got = t.pos[0];
            let err = (got - expected).abs();
            max_rel = max_rel.max(err / f64::from(travel));
            tend_err.push(err);
        }
        // Streamline from the pipe slice. Q needs rotation, which a
        // parabola has none of (Q <= 0 by construction), so the Q data
        // product is measured on a solid-rotation field u = w x r.
        let line = streamline(&ux, &uy, fnx, fny, 0.0, 10.0, 40);
        let (qnx, qny) = (21usize, 21usize);
        let mut rux = vec![0.0_f64; qnx * qny];
        let mut ruy = vec![0.0_f64; qnx * qny];
        for y in 0..qny {
            for x in 0..qnx {
                rux[y * qnx + x] = -((y as f64) - 10.0) * 0.01;
                ruy[y * qnx + x] = ((x as f64) - 10.0) * 0.01;
            }
        }
        let q = q_criterion_2d(qnx, qny, &rux, &ruy);
        let (cells, qpeak) = q_isosurface_cells(&q, 0.0);
        let q_pipe = q_criterion_2d(fnx, fny, &ux, &uy);
        let q_pipe_peak = q_pipe.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        report["tracer_pipe"] = serde_json::json!({
            "adapter": res.adapter_name,
            "umax_measured": res.ux_by_y[(ny / 2) as usize],
            "umax_theory": umax_th,
            "tracer_position_err_cells": tend_err,
            "streamline_points": line.len(),
            "q_peak_rotation": qpeak,
            "q_positive_cells_rotation": cells.len(),
            "q_peak_pipe_shear": q_pipe_peak,
        });
    }

    // Case P1: settling sphere in still fluid vs analytic Stokes terminal
    // velocity. R=2 cells, density ratio 1.5, nu=0.1, g=0.001 (lattice).
    {
        let (r, dr, nu, g) = (2.0_f64, 1.5_f64, 0.1_f64, 0.001_f64);
        let p0 = CoupledParticle::new([0.0; 3], r, dr);
        let ut = p0.stokes_terminal_velocity(nu, g);
        let run = run_settling_case(r, dr, nu, g, 6000, 1.0);
        let vy = run.final_vel[1];
        let units = blackbird_gpu::job4_units::LbmUnits::from_physical_case(
            0.001, 4.0, ut.abs(), 0.01, 1000.0,
        );
        report["settling_sphere"] = serde_json::json!({
            "ut_stokes_lbm": ut,
            "vy_measured_lbm": vy,
            "rel_err_vs_stokes": (vy.abs() - ut).abs() / ut,
            "momentum_residual": run.momentum_residual,
            "vy_si_mps": units.speed_to_si(vy),
            "steps": run.vy_history.len(),
        });
    }

    // Case P2: neutrally buoyant particle in uniform flow follows the flow.
    {
        let run = run_neutral_buoyancy_case(0.05, 1.5, 0.05, 2000, 1.0);
        report["neutral_buoyancy"] = serde_json::json!({
            "u_flow_lbm": 0.05,
            "vx_final_lbm": run.final_vel[0],
            "err": (run.final_vel[0] - 0.05).abs(),
            "momentum_residual": run.momentum_residual,
            "x_travel_cells": run.final_pos[0],
        });
    }

    // Case C1: GPU two-way coupling, blocked runner. Coupled run injects
    // the particle reaction into the GPU fluid; control run keeps it off.
    // Response = coupled minus control ux at the particle cell.
    {
        let ctrl = blackbird_gpu::job5_blocked::run_blocked_coupled_case(1200, 20, false)?;
        let coup = blackbird_gpu::job5_blocked::run_blocked_coupled_case(1200, 20, true)?;
        let response = coup.ux_at_cell_end - ctrl.ux_at_cell_end;
        let units = blackbird_gpu::job4_units::LbmUnits::from_physical_case(
            0.002, 3.0, 1.0, 0.05, 1000.0,
        );
        report["gpu_two_way_coupling"] = serde_json::json!({
            "adapter": coup.adapter_name,
            "coupled": true,
            "ux_cell_control_end": ctrl.ux_at_cell_end,
            "ux_cell_coupled_end": coup.ux_at_cell_end,
            "fluid_response_ux": response,
            "ux_neighbour_coupled_end": coup.ux_neighbour_end,
            "particle_vel_final": coup.particle_vel_final,
            "particle_impulse_final": coup.particle_impulse_final,
            "fluid_impulse_injected": coup.fluid_impulse_injected,
            "momentum_residual": coup.momentum_residual,
            "max_speed_coupled": coup.max_speed,
            "max_speed_control": ctrl.max_speed,
            "finite_coupled": coup.finite,
            "finite_control": ctrl.finite,
            "fluid_impulse_si_proxy": units.force_to_si(coup.fluid_impulse_injected[0]),
        });
    }

    // Case P3: rising sphere (density ratio < 1) — mirror of settling.
    {
        let (r, dr, nu, g) = (2.0_f64, 0.5_f64, 0.1_f64, 0.001_f64);
        let p0 = CoupledParticle::new([0.0; 3], r, dr);
        let ut = p0.stokes_terminal_velocity(nu, g);
        let run = run_settling_case(r, dr, nu, g, 6000, 1.0);
        report["rising_sphere"] = serde_json::json!({
            "ut_stokes_lbm": ut,
            "vy_measured_lbm": run.final_vel[1],
            "rel_err_vs_stokes": (run.final_vel[1].abs() - ut.abs()).abs() / ut.abs().max(1e-30),
            "momentum_residual": run.momentum_residual,
        });
    }
    Ok(report)
}

/// Job 6 (scale): governor arithmetic on the live GPU budget. The
/// refusal cases go through `validate_lattice_budget`, the same gate
/// the bench and case runners hit before allocating any buffer.
fn lbm_job6_report() -> Result<serde_json::Value> {
    use blackbird_gpu::job6_scale::{check_live_lattice, live_budget_info, scale_arithmetic};
    let info = live_budget_info();
    let budget = &info.budget;
    let mut report = serde_json::json!({
        "adapter": info.adapter_name,
        "tier": format!("{:?}", info.tier),
        "supports_f16": info.supports_f16,
        "usable_vram_mb": budget.usable_vram_mb,
        "hard_limit_mb": budget.hard_limit_mb,
        "max_storage_binding_bytes": budget.max_storage_binding_bytes,
    });

    // Largest-fit arithmetic per storage mode (55 B/cell FP16, 96 FP32).
    for (key, bpc) in [("fp16_55b", 55_u64), ("fp32_96b", 96_u64)] {
        let a = scale_arithmetic(budget, bpc);
        let plan = a.largest_cubic_plan.as_ref();
        report[key] = serde_json::json!({
            "bytes_per_cell": a.bytes_per_cell,
            "limit_bytes": a.limit_bytes,
            "max_fitting_cells": a.max_fitting_cells,
            "largest_cubic_dim": a.largest_cubic,
            "largest_cubic_cells": a.largest_cubic_cells,
            "largest_cubic_requested_mb": plan.map(|p| p.requested_mb),
            "largest_cubic_headroom_mb": plan.map(|p| p.headroom_mb),
            "largest_cubic_num_chunks": plan.map(|p| p.num_chunks),
            "largest_cubic_chunk_bytes": plan.map(|p| p.chunk_bytes),
            "next_cubic_dim": a.largest_cubic + 1,
            "next_cubic_refused": a.next_cubic_refused,
            "next_cubic_suggested_dim": a.next_cubic_error,
        });
    }

    // Refusal through the live gate used by bench/case runners.
    // 512^3 at both storage modes must refuse with the largest-fit hint.
    let mut refusals = serde_json::json!({});
    for (key, bpc) in [("fp16_512cubed", 55_u64), ("fp32_512cubed", 96_u64)] {
        match check_live_lattice(512, 512, 512, bpc) {
            Err(e) => {
                refusals[key] = serde_json::json!({
                    "refused": true,
                    "suggested_cubic_dim": budget.largest_fitting_cubic(bpc),
                    "message": e.to_string(),
                });
            }
            Ok(plan) => {
                refusals[key] = serde_json::json!({
                    "refused": false,
                    "requested_mb": plan.requested_mb,
                    "message": "accepted (unexpected on this budget)",
                });
            }
        }
    }
    report["refusals"] = refusals;

    // A fitting lattice through the same gate (256^3 FP16 fits the
    // discrete budget with headroom; reported only, never allocated here).
    match check_live_lattice(256, 256, 256, 55) {
        Ok(plan) => {
            report["fit_256cubed_fp16"] = serde_json::json!({
                "accepted": true,
                "requested_mb": plan.requested_mb,
                "headroom_mb": plan.headroom_mb,
                "num_chunks": plan.num_chunks,
            });
        }
        Err(e) => {
            report["fit_256cubed_fp16"] = serde_json::json!({
                "accepted": false,
                "message": e.to_string(),
            });
        }
    }
    Ok(report)
}

/// Job 8 (checkpoint/restart): pipe flow in a channel with a Guo body
/// force. Gate: run A for 61 steps continuous; run B for 37 steps,
/// save the raw state, restore it into a fresh session, run 24 more.
/// The restored state hash and every decoded f value must match run A
/// exactly. Repeated with an even split (40 + 21) and FP32 storage.
/// An odd split exercises the Esoteric-Pull pair-swap parity path.
fn lbm_job8_report() -> Result<serde_json::Value> {
    use blackbird_gpu::{
        LbmCase, run_lbm_case_checkpointed, run_lbm_case_from_checkpoint,
    };
    let mut report = serde_json::json!({});
    let flags = LbmCase::channel_flags(24, 12, 8);
    let mk = |steps: u32, fp32: bool, collision: blackbird_gpu::LbmCollision| {
        let mut c = LbmCase::new(24, 12, 8, steps, flags.clone());
        c.omega = 1.1;
        c.body_fx = 2e-6;
        c.force_fp32 = fp32;
        c.collision = collision;
        c
    };
    let cmp = |label: &str,
               cont: &blackbird_gpu::LbmCheckpoint,
               rest: &blackbird_gpu::LbmCheckpoint,
               report: &mut serde_json::Value| {
        let mut max_diff = 0.0_f32;
        let mut n_diff = 0usize;
        for (a, b) in cont.lo.iter().zip(rest.lo.iter()).chain(cont.hi.iter().zip(rest.hi.iter())) {
            let d = (a - b).abs();
            if d > 0.0 {
                n_diff += 1;
            }
            max_diff = max_diff.max(d);
        }
        report[label] = serde_json::json!({
            "continuous_steps": cont.steps_done,
            "restored_steps": rest.steps_done,
            "continuous_hash": format!("{:016x}", cont.state_hash()),
            "restored_hash": format!("{:016x}", rest.state_hash()),
            "hash_equal": cont.state_hash() == rest.state_hash(),
            "differing_values": n_diff,
            "max_abs_diff": max_diff,
            "stored_values": cont.stored_len(),
            "use_f16": cont.use_f16,
        });
    };
    // Odd split, default storage on this adapter.
    {
        let (_r, _f, cont) = run_lbm_case_checkpointed(&mk(61, false, blackbird_gpu::LbmCollision::Srt))?;
        let (_r, _f, mid) = run_lbm_case_checkpointed(&mk(37, false, blackbird_gpu::LbmCollision::Srt))?;
        let mid_hash = mid.state_hash();
        // Simulate a file round trip through JSON-free bytes: copy state.
        let mut restored = mid.clone();
        let (_r2, _f2, after) = run_lbm_case_from_checkpoint(&mk(24, false, blackbird_gpu::LbmCollision::Srt), &restored)?;
        restored = after.clone();
        report["split37_odd"] = serde_json::json!({ "mid_hash": format!("{:016x}", mid_hash) });
        cmp("split37_odd_total", &cont, &restored, &mut report);
        report["split37_odd_scheme"] = serde_json::json!({ "use_f16": cont.use_f16 });
    }
    // Even split.
    {
        let (_r, _f, cont) = run_lbm_case_checkpointed(&mk(61, false, blackbird_gpu::LbmCollision::Srt))?;
        let (_r, _f, mid) = run_lbm_case_checkpointed(&mk(40, false, blackbird_gpu::LbmCollision::Srt))?;
        let (_r2, _f2, after) = run_lbm_case_from_checkpoint(&mk(21, false, blackbird_gpu::LbmCollision::Srt), &mid)?;
        cmp("split40_even_total", &cont, &after, &mut report);
    }
    // FP32 forced storage, TRT collision.
    {
        let (_r, _f, cont) = run_lbm_case_checkpointed(&mk(61, true, blackbird_gpu::LbmCollision::Trt))?;
        let (_r, _f, mid) = run_lbm_case_checkpointed(&mk(37, true, blackbird_gpu::LbmCollision::Trt))?;
        let (_r2, _f2, after) = run_lbm_case_from_checkpoint(&mk(24, true, blackbird_gpu::LbmCollision::Trt), &mid)?;
        cmp("fp32_trt_split37", &cont, &after, &mut report);
    }
    Ok(report)
}

/// Job 7 (geometry fast path): GPU voxelizer vs the CPU voxelizer on
/// the same mesh, marching-cubes surface of a solid sphere, and the
/// Q-field iso-surface from the Job 5 rotation field.
fn lbm_job7_report() -> Result<serde_json::Value> {
    use blackbird_gpu::external_lbm::voxelize_mesh_to_grid;
    use blackbird_gpu::job4_mesh::sphere_mesh;
    use blackbird_gpu::job5_particles::q_criterion_2d;
    use blackbird_gpu::job7_geometry::{
        marching_cubes_mesh, mesh_signed_volume, mesh_total_area, voxelize_mesh_gpu,
    };
    let mut report = serde_json::json!({});

    // Case G1: sphere mesh voxelized on GPU and CPU; flags must match.
    {
        let (pos, tris) = sphere_mesh([0.35, 0.5, 0.5], 0.08, 20, 28);
        let (nx, ny, nz) = (80usize, 64usize, 64usize);
        let dmin = [0.0, 0.0, 0.0];
        let dmax = [1.2, 1.0, 1.0];
        let t_cpu = std::time::Instant::now();
        let cpu = voxelize_mesh_to_grid(&pos, &tris, dmin, dmax, nx, ny, nz);
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        let gpu = voxelize_mesh_gpu(&pos, &tris, dmin, dmax, nx, ny, nz)?;
        let flag_mismatch = cpu
            .flags
            .iter()
            .zip(gpu.grid.flags.iter())
            .filter(|(&a, &b)| a != b)
            .count();
        let mut max_q_err = 0.0_f32;
        for (&a, &b) in cpu.wall_q.iter().zip(gpu.grid.wall_q.iter()) {
            max_q_err = max_q_err.max((a - b).abs());
        }
        report["gpu_voxelizer_sphere"] = serde_json::json!({
            "adapter": gpu.adapter_name,
            "grid": [nx, ny, nz],
            "triangles": tris.len(),
            "cpu_solid_cells": cpu.solid_count,
            "gpu_solid_cells": gpu.grid.solid_count,
            "flag_mismatch_cells": flag_mismatch,
            "wall_q_max_err": max_q_err,
            "cpu_ms": cpu_ms,
            "gpu_ms": gpu.elapsed_ms,
            "speedup_vs_cpu": if gpu.elapsed_ms > 0.0 { cpu_ms / gpu.elapsed_ms } else { 0.0 },
            "max_hits_per_column_cap": blackbird_gpu::job7_geometry::GPU_VOXEL_MAX_HITS,
        });
    }

    // Case G2: marching-cubes surface of the same sphere from voxel
    // occupancy (field 1 inside solid, 0 outside; iso 0.5). Volume and
    // area vs the analytic sphere. Positions use cell centres.
    {
        let (pos, tris) = sphere_mesh([0.35, 0.5, 0.5], 0.08, 20, 28);
        let (nx, ny, nz) = (80usize, 64usize, 64usize);
        let dmin = [0.0, 0.0, 0.0];
        let dmax = [1.2, 1.0, 1.0];
        let grid = voxelize_mesh_to_grid(&pos, &tris, dmin, dmax, nx, ny, nz);
        let spacing = [grid.dx, grid.dx, grid.dx];
        // Occupancy field on cell centres, extended one cell each side
        // so the surface loop closes inside the node grid.
        let field: Vec<f64> = grid.flags.iter().map(|&f| if f == 1 { 1.0 } else { 0.0 }).collect();
        let (positions, normals) = marching_cubes_mesh(&field, nx, ny, nz, dmin, spacing, 0.5);
        let vol = mesh_signed_volume(&positions).abs();
        let vol_exact = 4.0 / 3.0 * std::f64::consts::PI * 0.08_f64.powi(3);
        let area = mesh_total_area(&positions);
        let area_exact = 4.0 * std::f64::consts::PI * 0.08_f64.powi(2);
        report["marching_cubes_sphere"] = serde_json::json!({
            "triangles": positions.len() / 3,
            "normals": normals.len(),
            "volume": vol,
            "volume_exact": vol_exact,
            "volume_rel_err": (vol - vol_exact).abs() / vol_exact,
            "area": area,
            "area_exact": area_exact,
            "area_rel_err": (area - area_exact).abs() / area_exact,
            "solid_cells": grid.solid_count,
        });
    }

    // Case G3: Q-criterion iso-surface data from the Job 5 solid-
    // rotation field (2D Q lifted to a thin 3D slab, iso Q = 2.5e-5).
    {
        let (qnx, qny) = (21usize, 21usize);
        let mut rux = vec![0.0_f64; qnx * qny];
        let mut ruy = vec![0.0_f64; qnx * qny];
        for y in 0..qny {
            for x in 0..qnx {
                rux[y * qnx + x] = -((y as f64) - 10.0) * 0.01;
                ruy[y * qnx + x] = ((x as f64) - 10.0) * 0.01;
            }
        }
        let q = q_criterion_2d(qnx, qny, &rux, &ruy);
        // Lift to nz=3 identical slabs so the 3D extractor runs.
        let nz = 3usize;
        let mut field3 = vec![0.0_f64; qnx * qny * nz];
        for z in 0..nz {
            for i in 0..qnx * qny {
                field3[z * qnx * qny + i] = q[i];
            }
        }
        let (positions, _n) = marching_cubes_mesh(
            &field3, qnx, qny, nz, [0.0; 3], [1.0; 3], 2.5e-5,
        );
        let q_peak = q.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        report["q_isosurface_rotation"] = serde_json::json!({
            "iso": 2.5e-5,
            "q_peak": q_peak,
            "triangles": positions.len() / 3,
            "positive_cells": q.iter().filter(|&&v| v > 0.0).count(),
        });
    }
    Ok(report)
}

fn lbm_job4_report() -> Result<serde_json::Value> {
    use blackbird_gpu::external_lbm::{solve_external_lbm_3d, voxelize_mesh_to_grid};
    use blackbird_gpu::job4_moving::{
        CYLINDER_CD_RE25000, run_rotating_sphere_case, run_translated_block_core_case,
        sphere_drag_reference, sphere_units,
    };
    let mut report = serde_json::json!({});

    // Case S1: sphere at Re = 100 (Clift Cd ~ 1.09) — a regime this grid
    // resolves; the Re=1e4 Newton value 0.47 is reported for comparison.
    {
        let (nx, ny, nz) = (80usize, 64usize, 64usize);
        let center = [0.35, 0.5, 0.5];
        let r = 0.08;
        let (pos, tris) = blackbird_gpu::job4_mesh::sphere_mesh(center, r, 20, 28);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, 0.0, 0.0], [1.2, 1.0, 1.0], nx, ny, nz);
        let d_cells = 2.0 * r / (1.2 / (nx as f64));
        let area = std::f64::consts::PI * d_cells * d_cells / 4.0;
        let res = solve_external_lbm_3d(&grid, 0.05, 100.0, d_cells, area, 2500)?;
        let units = sphere_units(0.1, d_cells, 0.05, 5.0, 1.225);
        report["sphere_re100"] = serde_json::json!({
            "cd_measured": res.cd,
            "cd_reference_re100": sphere_drag_reference(100.0),
            "cd_reference_re1e4_newton": sphere_drag_reference(1.0e4),
            "backend": res.backend,
            "solid_cells": res.solid_cells,
            "torque_lbm": res.torque_lbm,
            "torque_si_nm": units.torque_to_si(res.torque_lbm[2]),
            "force_si_n": units.force_to_si(res.force_lbm[0]),
            "adapter": res.backend,
        });
    }

    // Case S2: Stokes sphere at Re = 1 (Cd = 24 analytic in the Stokes
    // limit; Oseen corrections make this an order check, not a 1% gate).
    // Re<1 needs nu > u*D, i.e. tau > ~3.5, outside omega's stable range.
    {
        let (nx, ny, nz) = (64usize, 48usize, 48usize);
        let center = [0.3, 0.5, 0.5];
        let r = 0.08;
        let (pos, tris) = blackbird_gpu::job4_mesh::sphere_mesh(center, r, 18, 26);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, 0.0, 0.0], [1.2, 1.0, 1.0], nx, ny, nz);
        let d_cells = 2.0 * r / (1.2 / (nx as f64));
        let area = std::f64::consts::PI * d_cells * d_cells / 4.0;
        let res = solve_external_lbm_3d(&grid, 0.03, 1.0, d_cells, area, 3000)?;
        report["stokes_sphere_re1"] = serde_json::json!({
            "cd_measured": res.cd,
            "cd_stokes_analytic": sphere_drag_reference(1.0),
            "backend": res.backend,
            "solid_cells": res.solid_cells,
        });
    }

    // Case C1: finite cylinder (axis z) at Re = 25,000 vs published
    // Cd ~ 1.2 (subcritical). Flow along x; body axis z here is the
    // spanwise direction of the voxel box.
    {
        let (nx, ny, nz) = (80usize, 64usize, 48usize);
        let center = [0.35, 0.5, 0.5];
        let (pos, tris) = blackbird_gpu::job4_mesh::cylinder_mesh_z(center, 0.08, 0.24, 28);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, 0.0, 0.0], [1.2, 1.0, 1.0], nx, ny, nz);
        let d_cells = 0.16 / (1.2 / (nx as f64));
        let span_cells = 0.48 / (1.0 / (nz as f64));
        let area = d_cells * span_cells;
        let res = solve_external_lbm_3d(&grid, 0.05, 25_000.0, d_cells, area, 2000)?;
        report["cylinder_re25000"] = serde_json::json!({
            "cd_measured": res.cd,
            "cl_measured": res.cl,
            "cd_reference": CYLINDER_CD_RE25000,
            "backend": res.backend,
            "solid_cells": res.solid_cells,
            "torque_lbm": res.torque_lbm,
        });
    }

    // Case M1: rotating sphere, re-voxelised per block (external path).
    {
        let blocks = run_rotating_sphere_case(
            48, 36, 36, [0.5, 0.5, 0.5], 0.08, 0.04, 1000.0, 300, 3,
            std::f64::consts::PI / 6.0,
        )?;
        let cds: Vec<f64> = blocks.iter().map(|b| b.cd).collect();
        let fins: Vec<bool> = blocks.iter().map(|b| b.cd.is_finite()).collect();
        report["rotating_sphere"] = serde_json::json!({
            "blocks": blocks.len(),
            "cd_per_block": cds,
            "all_finite": fins.iter().all(|v| *v),
            "backend": blocks.first().map(|b| b.backend.clone()),
        });
    }

    // Case M2: translated block on the Job 3 core path (host flag upload).
    {
        let (s1, s2) = run_translated_block_core_case()?;
        report["translated_block_core"] = serde_json::json!({
            "max_speed_leg1": s1,
            "max_speed_leg2": s2,
            "bounded": s1.is_finite() && s2.is_finite() && s1 < 1.0 && s2 < 1.0,
        });
    }
    Ok(report)
}

fn lbm_cases_report() -> Result<serde_json::Value> {
    use blackbird_gpu::{LbmCase, LbmCollision};
    let mut report = serde_json::json!({});

    // Case A: periodic pipe (x/z periodic, y walls) driven by volume force.
    // On-the-fly: force doubles in the second half; flow must respond.
    let (nx, ny, nz, steps) = (24u32, 21u32, 4u32, 3000u32);
    let omega = 1.2_f64;
    let fx = 1e-6_f64;
    let h = (ny - 2) as f64;
    let nu_val = 1.0 / (3.0 * omega) - 1.0 / 3.0;
    let umax_theory = fx * h * h / (8.0 * nu_val.abs());
    let umax_theory_second = 2.0 * umax_theory;
    let mut pipe = LbmCase::new(nx, ny, nz, steps, LbmCase::channel_flags(nx, ny, nz));
    pipe.omega = omega;
    pipe.body_fx = fx;
    pipe.body_fx_second_half = Some(2.0 * fx);
    for (name, coll) in [("srt", LbmCollision::Srt), ("trt", LbmCollision::Trt)] {
        let mut c = pipe.clone();
        c.collision = coll;
        c.force_fp32 = true;
        let (res, _f) = blackbird_gpu::run_lbm_case(&c)?;
        let umax_meas = res.ux_by_y[(ny / 2) as usize];
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (j, &u) in res.ux_by_y.iter().enumerate().take((ny - 1) as usize).skip(1) {
            let yn = (j as f64 - 0.5) / (ny as f64 - 2.0);
            let ue = 4.0 * umax_meas * yn * (1.0 - yn);
            err_sq += (u - ue) * (u - ue);
            ref_sq += ue * ue;
        }
        let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
        report[format!("pipe_{name}_fp32")] = serde_json::json!({
            "umax_measured": umax_meas,
            "umax_theory_first_half_force": umax_theory,
            "umax_theory_second_half_force": umax_theory_second,
            "umax_ratio_to_first_half_theory": umax_meas / umax_theory,
            "profile_rel_l2_vs_parabola": rel_l2,
            "mean_rho": res.mean_rho,
            "total_mass": res.total_mass,
            "mean_abs_uy": res.mean_abs_uy,
            "max_speed": res.max_speed,
            "mlups": res.mlups,
            "adapter": res.adapter_name,
        });
    }

    // Case B: FP16 shifted vs FP32 field error on the same pipe (SRT, LES off).
    // Shorter run for speed; same setup as A without the force switch.
    let mut base = LbmCase::new(nx, ny, nz, 800, LbmCase::channel_flags(nx, ny, nz));
    base.omega = omega;
    base.body_fx = fx;
    let mut c32 = base.clone();
    c32.force_fp32 = true;
    let (r32, f32arr) = blackbird_gpu::run_lbm_case(&c32)?;
    let mut c16 = base.clone();
    c16.force_fp32 = false;
    let (r16, f16arr) = blackbird_gpu::run_lbm_case(&c16)?;
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (a, b) in f16arr.iter().zip(f32arr.iter()) {
        let d = (*a as f64) - (*b as f64);
        diff_sq += d * d;
        ref_sq += (*b as f64) * (*b as f64);
    }
    let f_rel = (diff_sq / ref_sq.max(1e-30)).sqrt();
    // ux profile difference too (more meaningful than raw f).
    let mut u_err = 0.0_f64;
    let mut u_ref = 0.0_f64;
    for (a, b) in r16.ux_by_y.iter().zip(r32.ux_by_y.iter()) {
        u_err += (a - b) * (a - b);
        u_ref += b * b;
    }
    report["fp16_vs_fp32"] = serde_json::json!({
        "f_field_rel_l2": f_rel,
        "ux_profile_rel_l2": (u_err / u_ref.max(1e-30)).sqrt(),
        "fp16_use_f16": r16.use_f16,
        "fp16_scheme": r16.fp16_scheme,
        "fp32_scheme": r32.fp16_scheme,
        "fp16_f_l2": r16.f_l2,
        "fp32_f_l2": r32.f_l2,
    });

    // Case C: velocity inlet (flag 5) at x=0, pressure outlet (flag 6)
    // at x=nx-1, solid y walls duct. Checks inlet pinning + outlet rho.
    let (dnx, dny, dnz) = (32u32, 16u32, 4u32);
    let mut dflags = LbmCase::channel_flags(dnx, dny, dnz);
    for z in 0..dnz {
        for y in 1..dny - 1 {
            dflags[(z * dnx * dny + y * dnx) as usize] = 5;
            dflags[(z * dnx * dny + y * dnx + dnx - 1) as usize] = 6;
        }
    }
    let mut duct = LbmCase::new(dnx, dny, dnz, 1200, dflags);
    duct.omega = 1.0;
    duct.u_inlet = 0.05;
    duct.rho_outlet = 1.0;
    duct.force_fp32 = true;
    let (dres, _df) = blackbird_gpu::run_lbm_case(&duct)?;
    report["duct_inlet_outlet"] = serde_json::json!({
        "mean_ux": dres.mean_ux,
        "mean_rho": dres.mean_rho,
        "rho_outlet_row": dres.rho_by_y[(dny / 2) as usize],
        "max_speed": dres.max_speed,
        "mlups": dres.mlups,
        "adapter": dres.adapter_name,
    });

    // Case D: LES on/off probe on the periodic pipe (Case A setup).
    // Both runs must stay bounded; LES adds dissipation, so its rms
    // fluctuation and max speed must not exceed the no-LES run by a
    // large factor, and neither may blow up.
    let mut les = LbmCase::new(16, 12, 4, 400, LbmCase::channel_flags(16, 12, 4));
    les.omega = 1.6;
    les.body_fx = 1e-3;
    les.force_fp32 = true;
    let (r_off, _) = blackbird_gpu::run_lbm_case(&les)?;
    les.cs_smag = 0.18;
    let (r_on, _) = blackbird_gpu::run_lbm_case(&les)?;
    report["les_probe"] = serde_json::json!({
        "les_off_max_speed": r_off.max_speed,
        "les_off_rms_fluct": r_off.rms_fluct,
        "les_on_max_speed": r_on.max_speed,
        "les_on_rms_fluct": r_on.rms_fluct,
        "cs_smag": 0.18,
        "les_off_umax": r_off.ux_by_y[6],
        "les_on_umax": r_on.ux_by_y[6],
    });
    Ok(report)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Run {
            case_file,
            scene,
            seed,
            progress,
        } => cmd_run(&case_file, scene.as_deref(), seed, progress),
        Commands::Script { action } => match action {
            ScriptCommands::Check { script_file } => cmd_script_check(&script_file),
            ScriptCommands::Fmt { script_file, check } => cmd_script_fmt(&script_file, check),
        },
        Commands::Polar {
            airfoil,
            re,
            mach,
            ncrit,
            alpha_start,
            alpha_end,
            alpha_step,
        } => cmd_polar(&airfoil, re, mach, ncrit, alpha_start, alpha_end, alpha_step),
        Commands::Scene {
            action: SceneCommands::Validate { case_file },
        } => cmd_scene_validate(&case_file),
        Commands::Project {
            action:
                ProjectCommands::Save {
                    project_file,
                    scene,
                    name,
                },
        } => cmd_project_save(&project_file, &scene, name.as_deref()),
        Commands::Project {
            action: ProjectCommands::Load { project_file },
        } => cmd_project_load(&project_file),
        Commands::Prefs { action } => match action {
            PrefsCommands::Show => cmd_prefs_show(),
            PrefsCommands::Set { key, value } => cmd_prefs_set(&key, &value),
        },
        Commands::Materials { action } => match action {
            MaterialsCommands::List { dir } => cmd_materials_list(dir.as_deref()),
            MaterialsCommands::Show { name, dir } => cmd_materials_show(&name, dir.as_deref()),
        },
        Commands::Reference { action } => match action {
            ReferenceCommands::List => cmd_reference_list(),
        },
        Commands::Cad {
            action:
                CadCommands::Validate {
                    mesh_file,
                    units,
                    repair,
                    repair_all,
                },
        } => cmd_cad_validate(&mesh_file, &units, repair, repair_all),
        Commands::Cad {
            action: CadCommands::Build { kind, out_file, params },
        } => cmd_cad_build(&kind, &out_file, params.as_deref()),
        Commands::Cad {
            action:
                CadCommands::ImportStep {
                    step_file,
                    units,
                    tool,
                    out_stl,
                },
        } => cmd_cad_import_step(&step_file, &units, &tool, out_stl.as_deref()),
        Commands::Cad {
            action:
                CadCommands::Edit {
                    in_step,
                    out_step,
                    op,
                    value,
                    tool_step,
                },
        } => cmd_cad_edit(&in_step, &out_step, &op, value, tool_step.as_deref()),
        Commands::Cad {
            action: CadCommands::Sketch { leg_a, leg_b },
        } => {
            use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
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
            let rep = sk.solve(40, 1e-9).map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "report": rep,
                "points": sk.points,
            }))?);
            Ok(())
        }
        Commands::Cad {
            action: CadCommands::FeatureTree { pattern_count, pitch, stl_out },
        } => {
            use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
            let mut tree = FeatureTree::default();
            tree.features.push(FeatureNode {
                id: "BaseExtrude".into(),
                suppressed: false,
                op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.2, depth_m: 0.5 },
            });
            tree.features.push(FeatureNode {
                id: "RibPattern".into(),
                suppressed: false,
                op: FeatureOp::LinearPattern { count: pattern_count.max(1), spacing_x_m: pitch.max(0.01) },
            });
            let body = tree.evaluate().map_err(|e| anyhow::anyhow!("{e}"))?;
            if let Some(out) = stl_out {
                let mut stl = String::from("solid blackbird_feature_tree\n");
                for t in &body.triangles {
                    let a = body.positions[t[0]];
                    let b = body.positions[t[1]];
                    let c = body.positions[t[2]];
                    stl.push_str(&format!(
                        "facet normal 0 0 0\n  outer loop\n    vertex {} {} {}\n    vertex {} {} {}\n    vertex {} {} {}\n  endloop\nendfacet\n",
                        a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]
                    ));
                }
                stl.push_str("endsolid blackbird_feature_tree\n");
                std::fs::write(&out, stl)?;
            }
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "active_feature_count": body.active_feature_count,
                "vertex_count": body.positions.len(),
                "triangle_count": body.triangles.len(),
            }))?);
            Ok(())
        }
        Commands::Cad {
            action: CadCommands::Mates { gap, bend_angle, svg_out },
        } => {
            use blackbird_cad::mates::{
                AssemblyMate, PartInstance, project_orthographic_svg, sheet_metal_flat_length,
                solve_mates_and_check_interference,
            };
            let mut parts = vec![
                PartInstance { name: "Spar".into(), min_local: [-0.5, -0.1, -0.1], max_local: [0.5, 0.1, 0.1], translation: [0.0; 3] },
                PartInstance { name: "Rib".into(), min_local: [-0.1, -0.1, -0.1], max_local: [0.1, 0.1, 0.1], translation: [0.2, 0.0, 0.0] },
            ];
            let overlaps = solve_mates_and_check_interference(
                &mut parts,
                &[AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: gap }],
            );
            let flat_length_m = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, bend_angle.clamp(1.0, 179.0), 0.4);
            let svg = project_orthographic_svg(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.2]], &[[0, 1, 2]], "AssemblyDrawing");
            if let Some(out) = svg_out {
                std::fs::write(&out, &svg)?;
            }
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "interference_pairs": overlaps,
                "sheet_metal_flat_length_m": flat_length_m,
                "svg_bytes": svg.len(),
            }))?);
            Ok(())
        }
        Commands::Aircraft { action } => match action {
            AircraftCommands::Build {
                input,
                out_dir,
                materials_dir,
            } => {
                let report =
                    cmd_aircraft_build(&input, &out_dir, materials_dir.as_deref())?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
            AircraftCommands::List { input } => cmd_aircraft_list(&input),
            AircraftCommands::Test { scene_file } => cmd_aircraft_test(&scene_file),
        },
        Commands::Mesh { action } => match action {
            MeshCommands::Generate { scene, out } => cmd_mesh_generate(&scene, &out),
            MeshCommands::Info { file } => cmd_mesh_info(&file),
            MeshCommands::Validate { file } => cmd_mesh_validate(&file),
        },
        Commands::Selection { action } => match action {
            SelectionCommands::List { scene_file } => {
                let out = cmd_selection_list(&scene_file)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
                Ok(())
            }
            SelectionCommands::Add {
                scene_file,
                name,
                target_group,
                target_component,
                material,
            } => {
                let out = cmd_selection_add(
                    &scene_file,
                    &name,
                    target_group.as_deref(),
                    target_component.as_deref(),
                    material.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&out)?);
                Ok(())
            }
            SelectionCommands::Remove { scene_file, name } => {
                let out = cmd_selection_remove(&scene_file, &name)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
                Ok(())
            }
        },
        Commands::GpuInfo {
            check_dims,
            bytes_per_cell,
        } => cmd_gpu_info(check_dims.as_deref(), bytes_per_cell),
        Commands::Tier => cmd_tier(),
        Commands::Weather { lat, lon, out_dir } => {
            let wx = blackbird_data::import_open_meteo(lat, lon)?;
            let path = blackbird_data::freeze_weather_to_dir(&out_dir, &wx)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "frozen_path": path.display().to_string(),
                    "weather": wx,
                }))?
            );
            Ok(())
        }
        Commands::Vlm {
            avl,
            span,
            chord,
            alpha,
            mach,
            ground_height,
        } => {
            if let Some(avl_path) = avl {
                let text = std::fs::read_to_string(&avl_path)
                    .with_context(|| format!("failed to read AVL file '{}'", avl_path.display()))?;
                let file = blackbird_solvers::parse_avl(&text)?;
                let out = blackbird_solvers::avl_solve_json(
                    &file,
                    &avl_path.display().to_string(),
                    alpha,
                    mach,
                )?;
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            let cfg = blackbird_solvers::VlmWingConfig {
                span_m: span.unwrap_or(6.0),
                root_chord_m: chord.unwrap_or(1.0),
                tip_chord_m: chord.unwrap_or(1.0),
                alpha_deg: alpha,
                mach,
                ground_height_m: ground_height,
                ..Default::default()
            };
            let res = blackbird_solvers::solve_vlm_wing(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Commands::Propwash { rpm, airspeed } => {
            let prop = blackbird_solvers::PropellerConfig {
                rpm,
                freestream_m_s: airspeed,
                ..Default::default()
            };
            let res = blackbird_solvers::solve_propwash_vlm(
                &prop,
                &blackbird_solvers::VlmWingConfig::default(),
            );
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Commands::LbmBench {
            dim,
            steps,
            collision,
            force_fp32,
        } => {
            let collision = match collision.as_str() {
                "srt" => blackbird_gpu::LbmCollision::Srt,
                "trt" => blackbird_gpu::LbmCollision::Trt,
                other => anyhow::bail!("unknown --collision {other:?} (expected srt or trt)"),
            };
            let res = blackbird_gpu::run_lbm_gpu_bench_opts(
                dim,
                dim,
                dim,
                steps,
                force_fp32,
                collision,
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Commands::LbmJob5 {} => {
            println!("{}", serde_json::to_string_pretty(&lbm_job5_report()?)?);
            Ok(())
        }
        Commands::LbmJob6 {} => {
            println!("{}", serde_json::to_string_pretty(&lbm_job6_report()?)?);
            Ok(())
        }
        Commands::LbmJob7 {} => {
            println!("{}", serde_json::to_string_pretty(&lbm_job7_report()?)?);
            Ok(())
        }
        Commands::LbmJob8 {} => {
            println!("{}", serde_json::to_string_pretty(&lbm_job8_report()?)?);
            Ok(())
        }
        Commands::LbmJob9 {} => {
            println!(
                "{}",
                serde_json::to_string_pretty(&blackbird_cluster::run_job9_report())?
            );
            Ok(())
        }
        Commands::Truth {} => {
            println!(
                "{}",
                serde_json::to_string_pretty(&blackbird_cluster::run_truth_sweep())?
            );
            Ok(())
        }
        Commands::Vehicle { kind, out_dir, materials_dir, params } => {
            use blackbird_cad::{AirplaneParams, DroneParams, VehiclePart};
            let mat_dir = materials_dir.unwrap_or_else(|| PathBuf::from("materials"));
            let materials = blackbird_structures::list_materials(Some(&mat_dir))
                .map_err(|e| anyhow::anyhow!("materials in {}: {e}", mat_dir.display()))?;
            let density = |name: &str| -> Option<f64> {
                materials.iter().find(|m| m.name == name).map(|m| m.rho_kg_m3)
            };
            let appearance = |name: &str| -> Option<([f32; 3], f64)> {
                materials
                    .iter()
                    .find(|m| m.name == name)
                    .and_then(|m| m.appearance)
                    .map(|a| (a.base_color_rgb, a.roughness))
            };
            let parts: Vec<VehiclePart>;
            let params_json: serde_json::Value;
            match kind.as_str() {
                "drone" => {
                    let p: DroneParams = match &params {
                        Some(f) => serde_json::from_str(&std::fs::read_to_string(f)?)?,
                        None => DroneParams::default(),
                    };
                    params_json = serde_json::to_value(&p)?;
                    parts = blackbird_cad::build_drone(&p)
                        .map_err(|e| anyhow::anyhow!("drone build: {e}"))?;
                }
                "airplane" => {
                    let p: AirplaneParams = match &params {
                        Some(f) => serde_json::from_str(&std::fs::read_to_string(f)?)?,
                        None => AirplaneParams::default(),
                    };
                    params_json = serde_json::to_value(&p)?;
                    parts = blackbird_cad::build_airplane(&p)
                        .map_err(|e| anyhow::anyhow!("airplane build: {e}"))?;
                }
                other => {
                    return Err(anyhow::anyhow!(
                        "kind must be drone or airplane (got '{other}')"
                    ));
                }
            }
            let report = blackbird_cad::write_vehicle_output(
                &kind,
                &params_json,
                &parts,
                &out_dir,
                &density,
                &appearance,
            )
            .map_err(|e| anyhow::anyhow!("vehicle output: {e}"))?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::LbmJob4 {} => {
            println!("{}", serde_json::to_string_pretty(&lbm_job4_report()?)?);
            Ok(())
        }
        Commands::LbmCases {} => {
            println!("{}", serde_json::to_string_pretty(&lbm_cases_report()?)?);
            Ok(())
        }
        Commands::Unsteady { k } => {
            let cfg = blackbird_solvers::unsteady::UnsteadyPitchConfig {
                reduced_freq_k: k,
                ..Default::default()
            };
            let res = blackbird_solvers::unsteady::solve_unsteady_pitch_gust(&cfg);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "peak_cl": res.peak_cl,
                    "min_cl": res.min_cl,
                    "hysteresis_delta_cl_at_mean": res.hysteresis_delta_cl_at_mean,
                    "sample_count": res.samples.len(),
                }))?
            );
            Ok(())
        }
        Commands::Struct { action } => match action {
            StructCommands::Run { scene_file } => cmd_struct_run(&scene_file),
            StructCommands::Validate { scene_file } => cmd_struct_validate(&scene_file),
            StructCommands::Modal { scene_file, modes } => cmd_struct_modal(&scene_file, modes),
            StructCommands::Thermal { scene_file } => cmd_struct_thermal(&scene_file),
            StructCommands::Buckling { scene_file, modes } => cmd_struct_buckling(&scene_file, modes),
            StructCommands::Fatigue { scene_file } => cmd_struct_fatigue(&scene_file),
            StructCommands::Fracture { scene_file } => cmd_struct_fracture(&scene_file),
            StructCommands::Optimize { nx, ny, vol_frac } => cmd_struct_optimize(nx, ny, vol_frac),
        },
        Commands::Demo { progress } => cmd_demo(progress),
        Commands::Report => cmd_report(),
        Commands::Verify { group, list_groups } => cmd_verify(group.as_deref(), list_groups),
        Commands::Live { action } => match action {
            LiveCommands::Cylinder { frames } => cmd_live_cylinder(frames),
        },
        Commands::Cfd { action } => cmd_cfd(action),
        Commands::Multiphysics { action } => cmd_multiphysics(action),
        Commands::Opt { action } => cmd_opt(action),
        Commands::Cluster { action } => cmd_cluster(action),
    }
}

fn cmd_cfd(action: CfdCommands) -> Result<()> {
    match action {
        CfdCommands::RansUnstructured { msh, re, iters, vtk_out } => {
            use blackbird_solvers::rans::RansModel;
            use blackbird_solvers::unstructured_rans::{
                UnstructuredFluidMesh, UnstructuredRansConfig, solve_unstructured_rans,
            };
            let msh_str = match msh {
                Some(p) => std::fs::read_to_string(&p)
                    .with_context(|| format!("reading Gmsh file {}", p.display()))?,
                None => UnstructuredFluidMesh::generate_channel_msh2(16, 8, 2.0, 0.5),
            };
            let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh_str)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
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
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            if let Some(out) = vtk_out {
                std::fs::write(&out, &res.vtk_legacy)?;
            }
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        CfdCommands::LbmExternal { stl, nx, ny, nz, re, steps } => {
            use blackbird_gpu::external_lbm::{solve_external_lbm_3d, voxelize_mesh_to_grid};
            let (pos, tris) = match stl {
                Some(p) => {
                    let mesh = blackbird_cad::load_and_validate_mesh(
                        &p,
                        CadUnits::from_flag("m")?,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                    (mesh.vertices_m, mesh.triangles)
                }
                None => (
                    vec![
                        [0.4, 0.35, 0.35], [0.6, 0.35, 0.35], [0.6, 0.65, 0.35], [0.4, 0.65, 0.35],
                        [0.4, 0.35, 0.65], [0.6, 0.35, 0.65], [0.6, 0.65, 0.65], [0.4, 0.65, 0.65],
                    ],
                    vec![
                        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
                    ],
                ),
            };
            let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0; 3], [1.0; 3], nx, ny, nz);
            let res = solve_external_lbm_3d(&grid, 0.05, re, (ny as f64) * 0.25, (ny * nz) as f64 * 0.06, steps)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        CfdCommands::VlmViscous { span, chord, alpha, mach, re, tc } => {
            use blackbird_solvers::vlm::{VlmWingConfig, solve_vlm_viscous_wing};
            let res = solve_vlm_viscous_wing(
                &VlmWingConfig {
                    span_m: span,
                    root_chord_m: chord,
                    tip_chord_m: chord,
                    alpha_deg: alpha,
                    mach,
                    n_span: 16,
                    n_chord: 4,
                    ground_height_m: None,
                },
                re,
                tc,
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
    }
}

fn cmd_multiphysics(action: MultiphysicsCommands) -> Result<()> {
    match action {
        MultiphysicsCommands::Cht { k_solid, h_conv, t_base, t_inf } => {
            use blackbird_solvers::cht::{ChtConfig, solve_conjugate_heat_transfer};
            let res = solve_conjugate_heat_transfer(&ChtConfig {
                wall_thickness_m: 0.01,
                k_solid_w_mk: k_solid,
                h_conv_w_m2k: h_conv,
                t_base_k: t_base,
                t_fluid_inf_k: t_inf,
                n_solid_cells: 24,
            });
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        MultiphysicsCommands::Acoustics { duct_length, c_sound } => {
            use blackbird_solvers::acoustics::{solve_fwh_compact_dipole, solve_helmholtz_duct_modes_hz};
            let f_hist: Vec<f64> = (0..64)
                .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin())
                .collect();
            let fwh = solve_fwh_compact_dipole(&f_hist, 1e-3, [0.0, 0.0, 10.0], c_sound);
            let modes = solve_helmholtz_duct_modes_hz(duct_length, c_sound, 40);
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "fwh": fwh,
                "helmholtz_modes_hz": modes,
            }))?);
            Ok(())
        }
        MultiphysicsCommands::Emag { freq_hz, jz } => {
            use blackbird_emag::{eddy_current_skin_depth_and_loss, solve_magnetostatics_2d};
            let (delta_m, p_eddy) = eddy_current_skin_depth_and_loss(freq_hz, 1000.0, 2.0e6, 1.2, 0.00035);
            let emag = solve_magnetostatics_2d(
                &[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [0.05, 0.05]],
                &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
                &[1.0; 4],
                &[jz; 4],
                &[true, true, true, true, false],
            ).map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "magnetostatics": emag,
                "skin_depth_m": delta_m,
                "eddy_loss_w_m3": p_eddy,
            }))?);
            Ok(())
        }
        MultiphysicsCommands::Fsi { velocity, steps } => {
            use blackbird_live::fsi::{AeroelasticConfig, solve_typical_section_flutter};
            let res = solve_typical_section_flutter(&AeroelasticConfig::default(), velocity, steps);
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
    }
}

fn cmd_opt(action: OptCommands) -> Result<()> {
    match action {
        OptCommands::DoeNsga2 { samples, generations } => {
            use blackbird_opt::{RbfSurrogate, latin_hypercube_sample, nsga2_minimize};
            let bounds = [(0.0, 1.0), (0.0, 1.0)];
            let x = latin_hypercube_sample(&bounds, samples, 42);
            let y: Vec<f64> = x.iter().map(|v| (v[0] - 0.3).powi(2) + (v[1] - 0.7).powi(2)).collect();
            let rbf = RbfSurrogate::fit(&x, &y, 0.5);
            let pareto = nsga2_minimize(&bounds, 24, generations, 7, |v| {
                vec![v[0].powi(2) + v[1].powi(2), (v[0] - 1.0).powi(2) + v[1].powi(2)]
            });
            let front0: Vec<_> = pareto.into_iter().filter(|i| i.rank == 0).collect();
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "lhs_samples": x.len(),
                "rbf_pred_at_opt": rbf.predict(&[0.3, 0.7]),
                "pareto_front_0": front0,
            }))?);
            Ok(())
        }
    }
}

fn cmd_cluster(action: ClusterCommands) -> Result<()> {
    match action {
        ClusterCommands::Inventory => {
            let inv = blackbird_cluster::probe_multi_gpu_inventory();
            println!("{}", serde_json::to_string_pretty(&inv)?);
            Ok(())
        }
        ClusterCommands::Partition { nx, ny, nz, ranks } => {
            let slabs = blackbird_cluster::partition_lbm_slabs(nx, ny, nz, ranks);
            println!("{}", serde_json::to_string_pretty(&slabs)?);
            Ok(())
        }
    }
}

fn cmd_live_cylinder(frames: usize) -> Result<()> {
    // Same grid the live verify gate uses (blackbird-live `verify_cylinder_re100_live`):
    // 384x256x1, Re=100, u=0.05, 70 substeps, dt=0.01. CPU Rayon fallback
    // when no GPU adapter is present.
    let mut stepper = CylinderLiveStepper::new(384, 256, 1, 100.0, 0.05, 70, 0.01)
        .map_err(|e| anyhow::anyhow!("{e}"))
        .context("creating live cylinder stepper")?;
    let frames = frames.clamp(1, 10);
    for _ in 0..frames {
        let out = stepper
            .step()
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("stepping live cylinder")?;
        let (particles, streaklines) = match &out.field {
            LiveFieldSnapshot::Flow2dSlice {
                particles,
                streaklines,
                ..
            } => (particles, streaklines),
            _ => anyhow::bail!("live cylinder step did not return a Flow2dSlice"),
        };
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "step_index": out.step_index,
                "sim_time_s": out.sim_time_s,
                "particles": particles,
                "streaklines": streaklines,
            }))?
        );
    }
    Ok(())
}

fn cmd_run(target_file: &Path, scene_override: Option<&Path>, seed: u64, progress: bool) -> Result<()> {
    if target_file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rn"))
    {
        let source = std::fs::read_to_string(target_file)
            .with_context(|| format!("reading Rune script {}", target_file.display()))?;
        let initial_scene = if let Some(sp) = scene_override {
            let raw = std::fs::read_to_string(sp)
                .with_context(|| format!("reading scene {}", sp.display()))?;
            Some(CaseScene::from_json_str(&raw)?)
        } else {
            None
        };
        let cfg = ScriptConfig {
            seed,
            ..Default::default()
        };
        let outcome = run_script(&source, initial_scene, &cfg)?;
        println!("{}", serde_json::to_string_pretty(&outcome)?);
        return Ok(());
    }

    let raw = std::fs::read_to_string(target_file)
        .with_context(|| format!("reading scene {}", target_file.display()))?;
    let mut scene = CaseScene::from_json_str(&raw)?;
    if seed != 0 {
        scene.seed = seed;
    }
    let base_dir = target_file
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    // GPU LBM bench stays at the adapter level: solvers cannot depend on gpu.
    if let Some(lbm) = blackbird_solvers::gpu_lbm_params(&scene) {
        let bench = blackbird_gpu::run_lbm_gpu_bench(lbm.nx, lbm.ny, lbm.nz, lbm.steps)?;
        let scene_hash = scene.canonical_hash()?;
        let atmo = scene.atmosphere.evaluate()?;
        let results_json = serde_json::json!({
            "scene_hash": scene_hash,
            "solver": scene.solver.name(),
            "atmosphere": atmo,
            "gpu_lbm_bench": bench,
            "note": "benchmark only; not a validated body-flow LBM solve",
        });
        let receipt = blackbird_solvers::build_receipt(
            &scene,
            &scene_hash,
            format!("run-{}", &scene_hash[..12]),
            bench.adapter_name.clone(),
            &results_json,
            blackbird_core::HeadlineCoefficients {
                cl: bench.mlups,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            },
        );
        let output = serde_json::json!({ "receipt": receipt, "results": results_json });
        println!("{}", serde_json::to_string_pretty(&output)?);
        return Ok(());
    }
    let out = blackbird_solvers::run_scene_with_events(&scene, &base_dir, |ev| {
        if progress {
            if let Ok(line) = serde_json::to_string(&ev) {
                eprintln!("{line}");
            }
        }
    })?;
    let host_gpu = probe_gpu()
        .map(|g| g.name)
        .unwrap_or_else(|_| "CPU-only / no wgpu adapter".to_string());
    let mut receipt = out.receipt;
    receipt.host_gpu = host_gpu;
    let output = serde_json::json!({
        "receipt": receipt,
        "results": out.results,
    });
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn cmd_polar(
    airfoil_spec: &str,
    re: f64,
    mach: f64,
    ncrit: f64,
    alpha_start: f64,
    alpha_end: f64,
    alpha_step: f64,
) -> Result<()> {
    let t0 = Instant::now();
    let foil = load_airfoil_from_spec(airfoil_spec, None)?;
    let cfg = Panel2dConfig {
        reynolds: re,
        mach,
        n_crit: ncrit,
        ..Default::default()
    };
    let nf_model = NeuralFoilSurrogate::default();
    let mut points = Vec::new();
    let step = alpha_step.abs().max(0.1);
    let mut alpha = alpha_start;
    while alpha <= alpha_end + 1e-9 {
        let panel = solve_airfoil_2d(&foil, alpha, &cfg)?;
        let nf = nf_model.predict_and_cross_check(&foil, alpha, re, mach, panel.cl, panel.cd);
        points.push(PolarPoint {
            panel_2d: panel,
            neuralfoil: nf,
        });
        alpha += step;
    }
    let canonical_polar = serde_json::json!({
        "airfoil": foil.name,
        "reynolds": re,
        "mach": mach,
        "points": points,
    });
    let results_hash = sha256_hex(&serde_json::to_vec(&canonical_polar)?);
    let out = PolarOutput {
        airfoil: foil.name,
        reynolds: re,
        mach,
        results_hash,
        elapsed_ms: t0.elapsed().as_millis(),
        points,
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn cmd_script_check(script_file: &Path) -> Result<()> {
    let source = std::fs::read_to_string(script_file)
        .with_context(|| format!("reading Rune script {}", script_file.display()))?;
    let report = check_script(&source)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn cmd_script_fmt(script_file: &Path, check_only: bool) -> Result<()> {
    let source = std::fs::read_to_string(script_file)
        .with_context(|| format!("reading Rune script {}", script_file.display()))?;
    let formatted = format_script(&source)?;
    if check_only {
        if formatted != source {
            anyhow::bail!("{} is not formatted", script_file.display());
        }
    } else {
        std::fs::write(script_file, formatted)?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "formatted": true,
            "file": script_file.display().to_string(),
        }))?
    );
    Ok(())
}

fn cmd_scene_validate(case_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(case_file)?;
    let scene = CaseScene::from_json_str(&raw)?;
    let hash = scene.canonical_hash()?;
    let report = blackbird_core::preflight(&scene);
    let first_blocker = report
        .blockers
        .first()
        .map(|blocker| (blocker.code.clone(), blocker.message.clone()));
    let out = serde_json::json!({
        "valid": report.ok,
        "schema_version": scene.schema_version,
        "case_name": scene.case_name,
        "scene_hash": hash,
        "preflight": report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    if let Some((code, message)) = first_blocker {
        anyhow::bail!("preflight blocker {code}: {message}");
    }
    Ok(())
}

fn cmd_project_save(project_file: &Path, scene_file: &Path, name: Option<&str>) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading scene file {}", scene_file.display()))?;
    let scene = CaseScene::from_json_str(&raw)?;
    let project_name = name.unwrap_or(&scene.case_name).to_string();
    let project = Project::new(&project_name, scene);
    project.save(project_file)?;
    let summary = project.summary(&[])?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn cmd_project_load(project_file: &Path) -> Result<()> {
    let report = Project::load(project_file)?;
    let summary = report.project.summary(&report.missing_runs)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn cmd_prefs_show() -> Result<()> {
    let (prefs, warning) = Preferences::load();
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    let out = serde_json::json!({
        "preferences": prefs,
        "path": Preferences::path().display().to_string(),
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn cmd_prefs_set(key: &str, value: &str) -> Result<()> {
    let (mut prefs, warning) = Preferences::load();
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    prefs
        .set(key, value)
        .with_context(|| format!("setting preference '{key}'"))?;
    prefs.save()?;
    println!("{}", serde_json::to_string_pretty(&prefs)?);
    Ok(())
}

fn cmd_reference_list() -> Result<()> {
    let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let manifest = load_reference_manifest(&project_root).map_err(anyhow::Error::msg)?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}

fn cmd_materials_list(dir: Option<&Path>) -> Result<()> {
    let records = blackbird_structures::list_materials(dir)?;
    println!("{}", serde_json::to_string_pretty(&records)?);
    Ok(())
}

fn cmd_materials_show(name: &str, dir: Option<&Path>) -> Result<()> {
    let record = blackbird_structures::load_material(name, dir)
        .with_context(|| format!("material '{name}' not found"))?;
    println!("{}", serde_json::to_string_pretty(&record)?);
    Ok(())
}

fn cmd_cad_validate(
    mesh_file: &Path,
    units_flag: &str,
    repair: bool,
    repair_all: bool,
) -> Result<()> {
    let units = CadUnits::from_flag(units_flag)?;
    let validated = if repair_all {
        let options = RepairOptions {
            max_hole_edges: 32,
            ..RepairOptions::small_fixes()
        };
        load_and_repair_mesh(mesh_file, units, options)?
    } else if repair {
        load_and_repair_mesh(mesh_file, units, RepairOptions::small_fixes())?
    } else {
        load_and_validate_mesh(mesh_file, units)?
    };
    let report_path = mesh_file.with_extension("validation.json");
    let json = serde_json::to_string_pretty(&validated.report)?;
    std::fs::write(&report_path, &json)?;
    println!("{json}");
    if !validated.report.valid_for_solver {
        anyhow::bail!("CAD validation failed; see {}", report_path.display());
    }
    Ok(())
}

fn cmd_cad_build(kind: &str, out_file: &Path, params_file: Option<&Path>) -> Result<()> {
    let read_params = |default_json: serde_json::Value| -> Result<serde_json::Value> {
        match params_file {
            Some(p) => {
                let text = std::fs::read_to_string(p)
                    .with_context(|| format!("reading body parameters {} ", p.display()))?;
                Ok(serde_json::from_str(&text)
                    .with_context(|| format!("parsing body parameters {} ", p.display()))?)
            }
            None => Ok(default_json),
        }
    };
    let (label, value) = match kind {
        "wing" => (
            "wing",
            read_params(serde_json::to_value(WingParams::default())?)?,
        ),
        "fuselage" => (
            "fuselage",
            read_params(serde_json::to_value(FuselageParams::default())?)?,
        ),
        "nacelle" => (
            "nacelle",
            read_params(serde_json::to_value(NacelleParams::default())?)?,
        ),
        other => anyhow::bail!("unknown body kind '{other}'; use wing, fuselage, or nacelle"),
    };
    let built = build_and_write_body(label, &value, out_file)
        .map_err(|e| anyhow::anyhow!("building {label} body: {e}"))?;
    let json = serde_json::to_string_pretty(&built.report)?;
    println!("{json}");
    if !built.report.valid_for_solver {
        anyhow::bail!(
            "generated {label} body is invalid; see {}",
            out_file.with_extension("validation.json").display()
        );
    }
    Ok(())
}

fn cmd_cad_import_step(
    step_file: &Path,
    units_flag: &str,
    tool: &str,
    out_stl: Option<&Path>,
) -> Result<()> {
    let units = CadUnits::from_flag(units_flag)?;
    let conv = match tool.to_ascii_lowercase().as_str() {
        "freecad" | "freecadcmd" => StepConverter::FreeCadCmd,
        "gmsh" => StepConverter::Gmsh,
        other => anyhow::bail!("unknown STEP converter '{other}'; use freecad or gmsh"),
    };
    let stl_path = out_stl
        .map(PathBuf::from)
        .unwrap_or_else(|| step_file.with_extension("stl"));
    let validated = import_step_external(step_file, &stl_path, units, conv)?;
    println!("{}", serde_json::to_string_pretty(&validated.report)?);
    Ok(())
}

fn cmd_cad_edit(
    in_step: &Path,
    out_step: &Path,
    op_str: &str,
    value: f64,
    tool_step: Option<&str>,
) -> Result<()> {
    let op = match op_str.to_ascii_lowercase().as_str() {
        "fillet" => BrepEditOp::Fillet { radius_m: value },
        "chamfer" => BrepEditOp::Chamfer { distance_m: value },
        "shell" => BrepEditOp::Shell { thickness_m: value },
        "union" => BrepEditOp::BooleanUnion {
            tool_step: tool_step
                .context("--tool-step is required for union")?
                .to_string(),
        },
        "cut" => BrepEditOp::BooleanCut {
            tool_step: tool_step
                .context("--tool-step is required for cut")?
                .to_string(),
        },
        other => anyhow::bail!("unknown B-rep op '{other}'; use fillet, chamfer, shell, union, or cut"),
    };
    edit_brep_external(in_step, out_step, &op)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "edited": true,
            "in_step": in_step.display().to_string(),
            "out_step": out_step.display().to_string(),
            "op": op_str,
        }))?
    );
    Ok(())
}

/// Generates the mesh for a scene file and returns the receipt.
/// Split out of `cmd_mesh_generate` so tests can assert on the
/// receipt (counts, group echo) instead of on printed stdout.
fn mesh_generate_from_scene(scene_file: &Path, out_dir: &Path) -> Result<MeshReceipt> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading scene {}", scene_file.display()))?;
    let scene = CaseScene::from_json_str(&raw)?;
    let spec = scene.mesh.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "scene '{}' has no 'mesh' field; add one, e.g. \"mesh\": {{\"size_field\": {{\"kind\": \"uniform\", \"h_max\": 0.5}}, \"physical_groups\": [{{\"name\": \"solid\", \"dimension\": 3}}]}}",
            scene_file.display()
        )
    })?;
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output directory {}", out_dir.display()))?;
    let geo_path = out_dir.join("case.geo");
    let msh_path = out_dir.join("case.msh");
    let (_mesh, receipt) = generate_mesh(
        spec,
        &geo_path,
        &msh_path,
        &scene.named_selections,
        &scene.material_assignments,
    )
    .with_context(|| format!("generating mesh from scene {}", scene_file.display()))?;
    if let Some(warning) = &receipt.version_mismatch_warning {
        eprintln!("warning: {warning}");
    }
    Ok(receipt)
}

fn cmd_mesh_generate(scene_file: &Path, out_dir: &Path) -> Result<()> {
    let receipt = mesh_generate_from_scene(scene_file, out_dir)?;
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

fn cmd_mesh_info(msh_file: &Path) -> Result<()> {
    let mesh = load_gmsh_msh2(msh_file)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "file": msh_file.display().to_string(),
            "format": "msh2",
            "node_count": mesh.nodes.len(),
            "element_count": mesh.elements.len(),
            "physical_groups": physical_groups_of(&mesh),
        }))?
    );
    Ok(())
}

fn cmd_mesh_validate(msh_file: &Path) -> Result<()> {
    let mesh = load_gmsh_msh2(msh_file)?;
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        anyhow::bail!(
            "mesh '{}' is empty: {} nodes, {} elements",
            msh_file.display(),
            mesh.nodes.len(),
            mesh.elements.len()
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "valid": true,
            "file": msh_file.display().to_string(),
            "node_count": mesh.nodes.len(),
            "element_count": mesh.elements.len(),
            "physical_groups": physical_groups_of(&mesh),
        }))?
    );
    Ok(())
}

/// Loads a scene JSON file (parse errors fail loudly).
fn load_scene_file(path: &Path) -> Result<CaseScene> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading scene {}", path.display()))?;
    Ok(CaseScene::from_json_str(&raw)?)
}

/// Writes a scene back as pretty JSON.
fn write_scene_file(path: &Path, scene: &CaseScene) -> Result<()> {
    let text = serde_json::to_string_pretty(scene)?;
    std::fs::write(path, text).with_context(|| format!("writing scene {}", path.display()))
}

/// Lists a scene's named selections + material assignments with a
/// `resolved` flag per selection. Read-only: a dangling reference is
/// listed with `resolved: false` and the reason, never failed on —
/// `scene validate` is the command that fails on it.
fn cmd_selection_list(scene_file: &Path) -> Result<serde_json::Value> {
    let scene = load_scene_file(scene_file)?;
    Ok(selection_list_json(&scene))
}

/// Adds a named selection (and, with `material`, a material assignment
/// for it) to a scene file, written back in place. Fails, without
/// writing, on an empty or duplicate name, on both/neither target
/// flag, or when the mutated scene would fail preflight.
fn cmd_selection_add(
    scene_file: &Path,
    name: &str,
    target_group: Option<&str>,
    target_component: Option<&str>,
    material: Option<&str>,
) -> Result<serde_json::Value> {
    if name.is_empty() {
        anyhow::bail!("selection name must not be empty: give the selection a non-empty name");
    }
    let target = match (target_group, target_component) {
        (Some(_), Some(_)) => {
            anyhow::bail!(
                "selection '{name}' has both --target-group and --target-component: give exactly one target"
            );
        }
        (None, None) => {
            anyhow::bail!(
                "selection '{name}' has no target: give exactly one of --target-group or --target-component"
            );
        }
        (Some(group), None) => SelectionTarget::PhysicalGroup {
            group: group.to_string(),
        },
        (None, Some(component)) => SelectionTarget::AircraftComponent {
            component: component.to_string(),
        },
    };
    let mut scene = load_scene_file(scene_file)?;
    if scene.named_selections.iter().any(|sel| sel.name == name) {
        anyhow::bail!(
            "named selection '{name}' already exists in this scene: choose a different name"
        );
    }
    scene.named_selections.push(NamedSelection {
        name: name.to_string(),
        target,
    });
    if let Some(material) = material {
        scene.material_assignments.push(MaterialAssignment {
            selection: name.to_string(),
            material: material.to_string(),
        });
    }
    // Never write a scene that fails preflight.
    let report = preflight(&scene);
    if !report.ok {
        let first = &report.blockers[0];
        anyhow::bail!(
            "selection '{name}' would fail preflight ({}): {}",
            first.code,
            first.message
        );
    }
    write_scene_file(scene_file, &scene)?;
    Ok(selection_list_json(&scene))
}

/// Removes a named selection and any material assignment referencing
/// it. Fails when the name does not exist.
fn cmd_selection_remove(scene_file: &Path, name: &str) -> Result<serde_json::Value> {
    let mut scene = load_scene_file(scene_file)?;
    let before = scene.named_selections.len();
    scene.named_selections.retain(|sel| sel.name != name);
    if scene.named_selections.len() == before {
        anyhow::bail!("no named selection '{name}' in this scene");
    }
    scene
        .material_assignments
        .retain(|assignment| assignment.selection != name);
    write_scene_file(scene_file, &scene)?;
    Ok(selection_list_json(&scene))
}

/// Loads an aircraft assembly from a standalone assembly JSON file
/// or from a scene JSON file carrying an `aircraft` field (a scene
/// file is recognised by having both `case_name` and `aircraft`).
/// The assembly is structurally validated before it is returned.
fn load_assembly_file(path: &Path) -> Result<AircraftAssembly> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading assembly file {}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    let assembly_value = match value.get("aircraft") {
        Some(aircraft) if value.get("case_name").is_some() => aircraft.clone(),
        _ => value,
    };
    let assembly: AircraftAssembly = serde_json::from_value(assembly_value)
        .with_context(|| format!("parsing aircraft assembly in {}", path.display()))?;
    assembly
        .validate()
        .with_context(|| format!("invalid aircraft assembly in {}", path.display()))?;
    Ok(assembly)
}

/// Named selections + material assignments carried by a scene file,
/// if the input is a scene JSON with an `aircraft` field; empty for
/// standalone assembly files, which carry no selections.
fn load_scene_selections(path: &Path) -> Result<(Vec<NamedSelection>, Vec<MaterialAssignment>)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading assembly file {}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    if value.get("aircraft").is_some() && value.get("case_name").is_some() {
        let scene = CaseScene::from_json_str(&raw)
            .with_context(|| format!("parsing scene in {}", path.display()))?;
        Ok((scene.named_selections, scene.material_assignments))
    } else {
        Ok((Vec::new(), Vec::new()))
    }
}

fn cmd_aircraft_build(
    input: &Path,
    out_dir: &Path,
    materials_dir: Option<&Path>,
) -> Result<serde_json::Value> {
    let assembly = load_assembly_file(input)?;
    let (named_selections, material_assignments) = load_scene_selections(input)?;
    let assembly_json = serde_json::to_value(&assembly)?;
    let report = build_aircraft(&assembly_json, out_dir)?;

    // Resolve each component's material to a mass. A missing material
    // fails loudly, naming the component and the name — never guessed.
    // Mass uses the body/housing volume only: the actuator disk of a
    // propeller engine is a display representation, not a solid part.
    let mut out = serde_json::to_value(&report)?;
    let mut total_mass_kg = 0.0_f64;
    // Per component: (mass_kg, density, material_source); None when no
    // material resolves for the component.
    let mut resolved: Vec<Option<(f64, f64, String)>> = Vec::new();
    for (component, component_report) in assembly.components.iter().zip(
        out["components"]
            .as_array_mut()
            .expect("components array")
            .iter_mut(),
    ) {
        match &component.material {
            Some(name) => {
                let record = load_material(name, materials_dir).with_context(|| {
                    format!(
                        "component '{}': material '{}' not found",
                        component.name, name
                    )
                })?;
                let mass_kg =
                    record.rho_kg_m3 * component_report["volume_m3"].as_f64().unwrap_or(0.0);
                total_mass_kg += mass_kg;
                resolved.push(Some((mass_kg, record.rho_kg_m3, "component".to_string())));
            }
            None => {
                resolved.push(None);
            }
        }
    }

    // F12: a material assignment whose selection targets an aircraft
    // component wins over the component's own material. Two assignments
    // selecting the same component with different materials fail loudly
    // (preflight blocks this as `assignment_conflict`; the build does
    // not run preflight, so it checks again here). The same material
    // twice applies once.
    let mut overridden: std::collections::HashMap<String, (String, String)> =
        std::collections::HashMap::new();
    for assignment in &material_assignments {
        let Some(selection) = named_selections
            .iter()
            .find(|sel| sel.name == assignment.selection)
        else {
            anyhow::bail!(
                "material assignment references selection '{}', which does not exist in this scene: add a named selection '{}', or fix the assignment",
                assignment.selection, assignment.selection
            );
        };
        let SelectionTarget::AircraftComponent { component: target } = &selection.target else {
            // Group-targeted assignments are mesh data, not build data.
            continue;
        };
        let Some(idx) = assembly
            .components
            .iter()
            .position(|component| &component.name == target)
        else {
            anyhow::bail!(
                "selection '{}' targets aircraft component '{}', which is not in this assembly",
                selection.name,
                target
            );
        };
        if let Some((previous_selection, previous_material)) = overridden.get(target) {
            if previous_material != &assignment.material {
                anyhow::bail!(
                    "material assignments '{}' (material '{}') and '{}' (material '{}') both select aircraft component '{}' with different materials: give the component one material, or retarget one of the selections",
                    previous_selection,
                    previous_material,
                    assignment.selection,
                    assignment.material,
                    target
                );
            }
            continue;
        }
        overridden.insert(
            target.clone(),
            (assignment.selection.clone(), assignment.material.clone()),
        );
        let record = load_material(&assignment.material, materials_dir).with_context(|| {
            format!(
                "selection '{}': component '{}': material '{}' not found",
                assignment.selection, target, assignment.material
            )
        })?;
        let volume_m3 = out["components"][idx]["volume_m3"].as_f64().unwrap_or(0.0);
        let mass_kg = record.rho_kg_m3 * volume_m3;
        if let Some((old_mass_kg, _, _)) = resolved[idx] {
            total_mass_kg -= old_mass_kg;
        }
        total_mass_kg += mass_kg;
        resolved[idx] = Some((
            mass_kg,
            record.rho_kg_m3,
            format!("selection:{}", assignment.selection),
        ));
    }

    // Write the resolved masses back into the report.
    let mut all_masses_known = true;
    for (component_report, entry) in out["components"]
        .as_array_mut()
        .expect("components array")
        .iter_mut()
        .zip(resolved.iter())
    {
        match entry {
            Some((mass_kg, density, source)) => {
                component_report["mass_kg"] = serde_json::json!(mass_kg);
                component_report["material_density_kg_m3"] = serde_json::json!(density);
                component_report["material_source"] = serde_json::json!(source);
            }
            None => {
                all_masses_known = false;
                component_report["mass_kg"] = serde_json::Value::Null;
                component_report["material_source"] = serde_json::Value::Null;
            }
        }
    }
    out["total_mass_kg"] = serde_json::json!(total_mass_kg);
    out["all_masses_known"] = serde_json::json!(all_masses_known);
    // Masses are solid-volume masses (density x built-mesh volume), not
    // hollow-structure masses: the parametric bodies are solid, so the
    // numbers overstate a real airframe. Label the basis on the report
    // so the figure is never mistaken for a flight mass.
    out["mass_basis"] = serde_json::json!("solid-volume");
    out["mass_note"] = serde_json::json!(
        "Component masses are solid-volume masses (material density x built-mesh volume), \
         not hollow-structure masses, and must not be used for performance estimates \
         without a structural model."
    );
    Ok(out)
}

fn cmd_aircraft_list(input: &Path) -> Result<()> {
    let assembly = load_assembly_file(input)?;
    let components: Vec<serde_json::Value> = assembly
        .components
        .iter()
        .map(|c| {
            serde_json::json!({
                "name": c.name,
                "kind": c.kind,
                "material": c.material,
                "params": c.params,
            })
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&components)?);
    Ok(())
}

fn cmd_aircraft_test(scene_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading scene {}", scene_file.display()))?;
    let scene = CaseScene::from_json_str(&raw)?;
    let base_dir = scene_file
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let out = run_scene(&scene, &base_dir)?;
    let output = serde_json::json!({
        "receipt": out.receipt,
        "results": out.results,
    });
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn cmd_gpu_info(check_dims: Option<&str>, bytes_per_cell: u64) -> Result<()> {
    let adapter = probe_gpu()?;
    let budget_check = if let Some(dims_str) = check_dims {
        let parts: Vec<u64> = dims_str
            .split(',')
            .map(|s| s.trim().parse::<u64>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("expected --check-dims Nx,Ny,Nz")?;
        if parts.len() != 3 {
            anyhow::bail!("expected 3 comma-separated dimensions for --check-dims");
        }
        match validate_lattice_budget(parts[0], parts[1], parts[2], bytes_per_cell) {
            Ok(plan) => serde_json::json!({ "status": "accepted", "plan": plan }),
            Err(err) => serde_json::json!({ "status": "refused", "reason": err.to_string() }),
        }
    } else {
        serde_json::json!({ "status": "not_requested" })
    };

    let out = serde_json::json!({
        "adapter": adapter,
        "vram_governor": budget_check,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn cmd_demo(progress: bool) -> Result<()> {
    let report = probe_gpu()?;
    let banner = tier_banner(&report);
    eprintln!("{banner}");
    let tier = match report.chosen_tier {
        HardwareTier::DiscreteGpu => "discrete_gpu",
        HardwareTier::IntegratedGpu => "integrated_gpu",
        HardwareTier::CpuFallback => "cpu_fallback",
        HardwareTier::SoftwareFallback => "software_fallback",
    };
    let gpu_note = match report.chosen_tier {
        HardwareTier::CpuFallback | HardwareTier::SoftwareFallback => {
            "GPU-dependent LBM bench skipped on CPU/software fallback tier"
        }
        _ => "GPU LBM bench available separately via `blackbird lbm-bench` (governor enforced)",
    };
    let suite = blackbird_solvers::run_demo_suite(Path::new("."), |ev| {
        if progress {
            if let Ok(line) = serde_json::to_string(&ev) {
                eprintln!("{line}");
            }
        }
    })?;
    let out = serde_json::json!({
        "tier": tier,
        "adapter": report.name,
        "banner": banner,
        "governor_limit_mb": report.governor_limit_mb,
        "gpu_note": gpu_note,
        "all_passed": suite.all_passed,
        "total_wall_ms": suite.total_wall_ms,
        "solvers": suite.solvers,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    if !suite.all_passed {
        anyhow::bail!("one or more demo solvers failed");
    }
    Ok(())
}

fn cmd_tier() -> Result<()> {
    let report = probe_gpu()?;
    let banner = tier_banner(&report);
    eprintln!("{banner}");
    let tier = match report.chosen_tier {
        HardwareTier::DiscreteGpu => "discrete_gpu",
        HardwareTier::IntegratedGpu => "integrated_gpu",
        HardwareTier::CpuFallback => "cpu_fallback",
        HardwareTier::SoftwareFallback => "software_fallback",
    };
    let out = serde_json::json!({
        "tier": tier,
        "adapter": report.name,
        "supports_f16": report.supports_f16,
        "governor_limit_mb": report.governor_limit_mb,
        "os_pool_mb": report.os_pool_mb,
        "banner": banner,
        "demo_eligible_solvers": blackbird_core::scene::SolverChoice::demo_eligible_solver_names(),
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn tier_verification() -> serde_json::Value {
    match probe_gpu() {
        Ok(report) => blackbird_gpu::verify_tier(&report),
        Err(e) => {
            serde_json::json!({
                "checked": false,
                "all_passed": false,
                "error": e.to_string(),
            })
        }
    }
}

fn cmd_verify(group: Option<&str>, list_groups: bool) -> Result<()> {
    if list_groups {
        let groups: Vec<serde_json::Value> = VerifyGroup::all()
            .iter()
            .map(|g| {
                serde_json::json!({
                    "name": g.name(),
                    "label": g.label(),
                    "in_verify": true,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "groups": groups,
                "note": "verify groups only; blackbird report adds realism_2d and progress_events, which are report groups, not verify groups",
            }))?
        );
        return Ok(());
    }
    let groups = VerifyGroup::parse_list(group.unwrap_or("")).map_err(anyhow::Error::msg)?;
    let (report, all_green, fail_group) = build_verify_report_for(&groups)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !all_green {
        anyhow::bail!("verification failed in group: {fail_group}");
    }
    Ok(())
}

fn cmd_report() -> Result<()> {
    let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let (verify_report, verify_green, _) = build_verify_report()?;

    // 2D realism benchmarks: Mcr, Cl_max (0012 & 2412), eN transition (10 points), Dryden gust
    let foil_0012 = Airfoil::naca4("0012", 65)?;
    let foil_2412 = Airfoil::naca4("2412", 65)?;
    let cfg = Panel2dConfig::default();
    let r0_0012 = solve_airfoil_2d(&foil_0012, 0.0, &cfg)?;
    let mcr_0012 = r0_0012.m_cr;
    let mcr_passed = (mcr_0012 - 0.73).abs() < 0.02;

    let mut cl_max_0012 = 0.0_f64;
    let mut cl_max_2412 = 0.0_f64;
    for a in 10..=18 {
        cl_max_0012 = cl_max_0012.max(solve_airfoil_2d(&foil_0012, a as f64, &cfg)?.cl);
        cl_max_2412 = cl_max_2412.max(solve_airfoil_2d(&foil_2412, a as f64, &cfg)?.cl);
    }
    let cl_max_0012_passed = (cl_max_0012 - 1.39).abs() / 1.39 < 0.05;
    let cl_max_2412_passed = (cl_max_2412 - 1.582).abs() / 1.582 < 0.05;

    let alphas = [0.0, 2.0, 4.0, 6.0, 8.0];
    let ref_0012 = [0.6872, 0.4743, 0.2536, 0.0816, 0.0382];
    let ref_2412 = [0.6618, 0.5228, 0.3698, 0.1762, 0.0541];
    let mut transition_points = Vec::new();
    let mut transition_all_passed = true;
    for (name, foil, refs) in [
        ("NACA 0012", &foil_0012, ref_0012),
        ("NACA 2412", &foil_2412, ref_2412),
    ] {
        for (&alpha, &x_ref) in alphas.iter().zip(refs.iter()) {
            let r = solve_airfoil_2d(foil, alpha, &cfg)?;
            let abs_err = (r.x_tr_upper - x_ref).abs();
            let passed = abs_err <= 0.05;
            if !passed {
                transition_all_passed = false;
            }
            transition_points.push(serde_json::json!({
                "airfoil": name,
                "alpha_deg": alpha,
                "computed_x_tr": r.x_tr_upper,
                "xfoil_ref": x_ref,
                "abs_err": abs_err,
                "gate": 0.05,
                "passed": passed,
            }));
        }
    }

    let gust_cfg = blackbird_solvers::DrydenConfig::default();
    let mut gust_a = blackbird_solvers::DrydenGustFilter::new(gust_cfg, 0.01);
    let mut gust_b = blackbird_solvers::DrydenGustFilter::new(gust_cfg, 0.01);
    let mut gust_match = true;
    for _ in 0..128 {
        let sa = gust_a.step();
        let sb = gust_b.step();
        if (sa - sb).abs() > 1e-12 {
            gust_match = false;
        }
    }

    // Progress-event contract check
    let first_sc = blackbird_core::CaseScene::first_flight_naca0012_scene()?;
    let plain = blackbird_solvers::run_scene(&first_sc, &project_root)?;
    let mut ev_count = 0usize;
    let with_ev = blackbird_solvers::run_scene_with_events(&first_sc, &project_root, |_| ev_count += 1)?;
    let progress_passed = plain.receipt.scene_hash == with_ev.receipt.scene_hash
        && plain.receipt.results_hash == with_ev.receipt.results_hash
        && ev_count == 4;

    // Demo suite: reuse the run already inside the verify report
    // (build_verify_report runs all groups including demo); running
    // it again here would execute the 6 solvers twice.
    let demo_suite = verify_report["demo_run"].clone();
    let demo_all_passed = demo_suite["all_passed"].as_bool().unwrap_or(false);

    let realism_ok = mcr_passed
        && cl_max_0012_passed
        && cl_max_2412_passed
        && transition_all_passed
        && gust_match;
    let report_all_green = verify_green && realism_ok && progress_passed && demo_all_passed;

    let out = serde_json::json!({
        "report_all_green": report_all_green,
        "tier_detection": verify_report["tier_verification"],
        "realism_2d": {
            "all_passed": realism_ok,
            "naca0012_mcr": { "measured": mcr_0012, "ref": 0.73, "tol": 0.02, "passed": mcr_passed },
            "naca0012_cl_max": { "measured": cl_max_0012, "ref": 1.39, "rel_tol": 0.05, "passed": cl_max_0012_passed },
            "naca2412_cl_max": { "measured": cl_max_2412, "ref": 1.582, "rel_tol": 0.05, "passed": cl_max_2412_passed },
            "transition_top_xtr": { "all_passed": transition_all_passed, "points": transition_points },
            "dryden_gust_deterministic": gust_match,
        },
        "progress_events": {
            "hash_preserved": plain.receipt.results_hash == with_ev.receipt.results_hash,
            "event_count": ev_count,
            "passed": progress_passed,
        },
        "demo_run": demo_suite,
        "verify_summary": verify_report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    if !report_all_green {
        anyhow::bail!("phase 1 report failed one or more gates");
    }
    Ok(())
}

fn build_verify_report() -> Result<(serde_json::Value, bool, &'static str)> {
    build_verify_report_for(&VerifyGroup::all())
}

/// Runs only the selected verify groups. Unselected groups are not run;
/// their JSON slots carry `{"checked": false, "skipped": true, "reason":
/// "not selected"}`. `all_green` is computed over selected groups only,
/// and `fail_group` names the first failing selected group (or `"none"`).
fn build_verify_report_for(
    groups: &[VerifyGroup],
) -> Result<(serde_json::Value, bool, &'static str)> {
    let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let selected = |group: VerifyGroup| groups.contains(&group);
    let skipped =
        || serde_json::json!({"checked": false, "skipped": true, "reason": "not selected"});

    let canonical = if selected(VerifyGroup::Canonical) {
        Some(run_canonical_verification())
    } else {
        None
    };
    let scene_verification = if selected(VerifyGroup::Scene) {
        Some(run_scene_verification(&project_root))
    } else {
        None
    };
    let structures_verification = if selected(VerifyGroup::Structures) {
        Some(run_structures_verification(Some(
            &project_root.join("materials"),
        )))
    } else {
        None
    };
    let live_verification = if selected(VerifyGroup::Live) {
        Some(run_live_verification())
    } else {
        None
    };

    let (airfoil_gates, all_airfoils_ok) = if selected(VerifyGroup::Airfoil) {
        let gates = run_airfoil_gates(&project_root)?;
        let ok = gates.iter().all(|g| g.passed);
        let values: Vec<serde_json::Value> = gates
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<_, _>>()?;
        (values, ok)
    } else {
        (Vec::new(), true)
    };

    // GPU bench smoke check (adapter level only; solvers cannot call gpu).
    // A tiny grid keeps verify fast. Success means "ran and reported MLUPS",
    // not a validated flow solve. Failure is reported, never faked as a pass.
    // NoAdapter is skipped (checked=false, skipped=true), not a failure.
    let gpu_bench = if selected(VerifyGroup::GpuLbmBench) {
        match blackbird_gpu::run_lbm_gpu_bench(32, 32, 32, 5) {
            Ok(b) => serde_json::json!({
                "checked": true,
                "passed": b.mlups.is_finite() && b.mlups >= 0.0,
                "adapter": b.adapter_name,
                "mlups": b.mlups,
                "note": "benchmark smoke check only; not a validated body-flow solve",
            }),
            Err(blackbird_gpu::GpuError::NoAdapter) => serde_json::json!({
                "checked": false,
                "skipped": true,
                "reason": "no suitable GPU adapter found via wgpu",
                "note": "bench was not run because this machine has no GPU adapter",
            }),
            Err(e) => serde_json::json!({
                "checked": true,
                "passed": false,
                "error": e.to_string(),
                "note": "adapter-level only; see lbm-bench command",
            }),
        }
    } else {
        skipped()
    };
    let gpu_ok = !selected(VerifyGroup::GpuLbmBench)
        || gpu_bench["passed"].as_bool().unwrap_or(false)
        || gpu_bench["skipped"].as_bool().unwrap_or(false);

    let canonical_ok = canonical.as_ref().map(|r| r.all_passed).unwrap_or(true);
    let scene_ok = scene_verification
        .as_ref()
        .map(|r| r.all_passed)
        .unwrap_or(true);
    let structures_ok = structures_verification
        .as_ref()
        .map(|r| r.all_passed)
        .unwrap_or(true);
    let live_all_green = live_verification
        .as_ref()
        .map(|r| r.all_passed)
        .unwrap_or(true);
    let phase_0_all_green = canonical_ok && all_airfoils_ok;
    let tier_verification = if selected(VerifyGroup::Tier) {
        tier_verification()
    } else {
        skipped()
    };
    let tier_all_green = if selected(VerifyGroup::Tier) {
        tier_verification["all_passed"].as_bool().unwrap_or(false)
    } else {
        true
    };
    // Demo suite (the 6 demo-eligible CPU solvers). It has a real slot in
    // this report: selecting only `demo` must run it, never report green
    // for having run nothing.
    let (demo_run, demo_ok) = if selected(VerifyGroup::Demo) {
        let suite = blackbird_solvers::run_demo_suite(&project_root, |_| {})?;
        let ok = suite.all_passed;
        (serde_json::to_value(&suite)?, ok)
    } else {
        (skipped(), true)
    };
    // Reference-numbers library (F9). Same honesty rule as demo:
    // selecting only `reference_library` must run it, never report
    // green for having run nothing. A manifest that cannot be loaded
    // at all fails the group with the error, not a silent pass.
    let (reference_library, reference_library_ok) = if selected(VerifyGroup::ReferenceLibrary) {
        match validate_reference_library(&project_root) {
            Ok(report) => {
                let ok = report.all_ok;
                let mut value = serde_json::to_value(&report)?;
                value["checked"] = serde_json::json!(true);
                value["passed"] = serde_json::json!(ok);
                (value, ok)
            }
            Err(e) => (
                serde_json::json!({"checked": true, "passed": false, "error": e}),
                false,
            ),
        }
    } else {
        (skipped(), true)
    };
    let (parity_p4_p7, parity_ok) = if selected(VerifyGroup::Scene) {
        let v = run_parity_p4_p7_verification();
        let ok = v["all_passed"].as_bool().unwrap_or(false);
        (v, ok)
    } else {
        (skipped(), true)
    };
    let all_green = phase_0_all_green
        && scene_ok
        && structures_ok
        && live_all_green
        && tier_all_green
        && gpu_ok
        && demo_ok
        && reference_library_ok
        && parity_ok;
    let report = serde_json::json!({
        "all_green": all_green,
        "phase_0_all_green": phase_0_all_green,
        "live_all_green": live_all_green,
        "tier_all_green": tier_all_green,
        "canonical_verification": canonical
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or_else(&skipped),
        "airfoil_gates": airfoil_gates,
        "scene_verification": scene_verification
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or_else(&skipped),
        "structures_verification": structures_verification
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or_else(&skipped),
        "live_verification": live_verification
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or_else(&skipped),
        "tier_verification": tier_verification,
        "gpu_lbm_bench": gpu_bench,
        "demo_run": demo_run,
        "reference_library": reference_library,
        "parity_p4_p7_verification": parity_p4_p7,
    });
    let group = if selected(VerifyGroup::Canonical) && !canonical_ok {
        "canonical"
    } else if selected(VerifyGroup::Airfoil) && !all_airfoils_ok {
        "airfoil"
    } else if selected(VerifyGroup::Scene) && !scene_ok {
        "scene"
    } else if selected(VerifyGroup::Structures) && !structures_ok {
        "structures"
    } else if selected(VerifyGroup::Live) && !live_all_green {
        "live"
    } else if selected(VerifyGroup::Tier) && !tier_all_green {
        "tier"
    } else if selected(VerifyGroup::GpuLbmBench) && !gpu_ok {
        "gpu_lbm_bench"
    } else if selected(VerifyGroup::Demo) && !demo_ok {
        "demo"
    } else if selected(VerifyGroup::ReferenceLibrary) && !reference_library_ok {
        "reference_library"
    } else if selected(VerifyGroup::Scene) && !parity_ok {
        "parity_p4_p7"
    } else {
        "none"
    };
    Ok((report, all_green, group))
}

fn run_parity_p4_p7_verification() -> serde_json::Value {
    use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
    use blackbird_cad::mates::{
        AssemblyMate, PartInstance, project_orthographic_svg, sheet_metal_flat_length,
        solve_mates_and_check_interference,
    };
    use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
    use blackbird_cluster::partition_lbm_slabs;
    use blackbird_emag::{eddy_current_skin_depth_and_loss, solve_magnetostatics_2d};
    use blackbird_gpu::external_lbm::{solve_external_lbm_3d, voxelize_mesh_to_grid};
    use blackbird_opt::{RbfSurrogate, latin_hypercube_sample, nsga2_minimize};
    use blackbird_solvers::acoustics::{solve_fwh_compact_dipole, solve_helmholtz_duct_modes_hz};
    use blackbird_solvers::cht::{ChtConfig, solve_conjugate_heat_transfer};
    use blackbird_solvers::rans::RansModel;
    use blackbird_solvers::unstructured_rans::{UnstructuredRansConfig, run_rans_grid_study};
    use blackbird_solvers::vlm::{VlmWingConfig, solve_vlm_viscous_wing};

    // P4: S1-S3/S6/S7 Unstructured RANS 3-grid study
    let rans_ok = run_rans_grid_study(&UnstructuredRansConfig {
        model: RansModel::KOmegaSst,
        reynolds: 1.0e5,
        freestream_u: 1.0,
        ref_area: 1.0,
        ref_chord: 1.0,
        iterations: 20,
    })
    .map(|r| r.passed)
    .unwrap_or(false);

    // P4: S4 External LBM (Bouzidi + Smagorinsky LES) on box bluff body
    let pos = [
        [0.4, 0.35, 0.35],
        [0.6, 0.35, 0.35],
        [0.6, 0.65, 0.35],
        [0.4, 0.65, 0.35],
        [0.4, 0.35, 0.65],
        [0.6, 0.35, 0.65],
        [0.6, 0.65, 0.65],
        [0.4, 0.65, 0.65],
    ];
    let tris = [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ];
    let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0; 3], [1.0; 3], 24, 16, 16);
    let ext_lbm_ok = solve_external_lbm_3d(&grid, 0.05, 1000.0, 5.0, 25.0, 15)
        .map(|r| r.solid_cells > 0 && r.cd.is_finite())
        .unwrap_or(false);

    // P4: S5 Viscous + Compressible VLM
    let vlm_ok = solve_vlm_viscous_wing(
        &VlmWingConfig {
            span_m: 8.0,
            root_chord_m: 1.2,
            tip_chord_m: 0.8,
            alpha_deg: 5.0,
            mach: 0.45,
            n_span: 10,
            n_chord: 4,
            ground_height_m: None,
        },
        3.0e6,
        0.12,
    )
    .map(|r| r.cl_compressible > r.inviscid.cl && r.cd_total > r.inviscid.cdi)
    .unwrap_or(false);

    // P5: Cluster LBM slab partitioning
    let slabs = partition_lbm_slabs(128, 64, 64, 4);
    let cluster_ok = slabs.len() == 4 && slabs.iter().map(|s| s.x_end - s.x_start).sum::<usize>() == 128;

    // P6: CHT, Acoustics, EMAG, DOE/NSGA-II
    let cht = solve_conjugate_heat_transfer(&ChtConfig {
        wall_thickness_m: 0.01,
        k_solid_w_mk: 160.0,
        h_conv_w_m2k: 450.0,
        t_base_k: 450.0,
        t_fluid_inf_k: 300.0,
        n_solid_cells: 20,
    });
    let cht_ok = (cht.t_interface_k - cht.analytic_t_interface_k).abs() < 1e-2;

    let f_hist: Vec<f64> = (0..64)
        .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin())
        .collect();
    let fwh = solve_fwh_compact_dipole(&f_hist, 1e-3, [0.0, 0.0, 10.0], 343.0);
    let modes = solve_helmholtz_duct_modes_hz(1.0, 343.0, 40);
    let acoustics_ok = fwh.oaspl_db > 0.0 && (modes[0] - 171.5).abs() < 2.0;

    let (delta, _) = eddy_current_skin_depth_and_loss(400.0, 1000.0, 2.0e6, 1.2, 0.00035);
    let emag_ok = solve_magnetostatics_2d(
        &[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [0.05, 0.05]],
        &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        &[1.0; 4],
        &[1.0e6; 4],
        &[true, true, true, true, false],
    )
    .map(|e| e.stored_energy_j_m > 0.0 && delta > 0.0)
    .unwrap_or(false);

    let bounds = [(0.0, 1.0), (0.0, 1.0)];
    let samples = latin_hypercube_sample(&bounds, 12, 42);
    let vals: Vec<f64> = samples.iter().map(|x| x[0] * x[0] + x[1] * x[1]).collect();
    let rbf = RbfSurrogate::fit(&samples, &vals, 0.5);
    let pareto = nsga2_minimize(&bounds, 16, 10, 7, |x| {
        vec![x[0].powi(2) + x[1].powi(2), (x[0] - 1.0).powi(2) + x[1].powi(2)]
    });
    let opt_ok = rbf.predict(&[0.0, 0.0]).is_finite() && pareto.iter().any(|p| p.rank == 0);

    // P7: CAD Sketcher, FeatureTree, Mates, Sheet Metal, 2D SVG
    let mut sk = Sketch2d {
        points: vec![
            SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
            SketchPoint { id: 1, x: 2.8, y: 0.2, fixed: false },
            SketchPoint { id: 2, x: 0.1, y: 4.1, fixed: false },
        ],
        constraints: vec![
            SketchConstraint::Horizontal { a: 0, b: 1 },
            SketchConstraint::Vertical { a: 0, b: 2 },
            SketchConstraint::Distance { a: 0, b: 1, dist: 3.0 },
            SketchConstraint::Distance { a: 0, b: 2, dist: 4.0 },
        ],
    };
    let sk_ok = sk.solve(40, 1e-9).map(|r| r.converged).unwrap_or(false);
    let mut tree = FeatureTree::default();
    tree.features.push(FeatureNode {
        id: "box".into(),
        suppressed: false,
        op: FeatureOp::ExtrudeBox { width_m: 1.0, height_m: 0.2, depth_m: 0.5 },
    });
    let ft_ok = tree.evaluate().map(|b| !b.triangles.is_empty()).unwrap_or(false);
    let mut parts = vec![
        PartInstance { name: "A".into(), min_local: [0.0; 3], max_local: [1.0, 0.2, 0.2], translation: [0.0; 3] },
        PartInstance { name: "B".into(), min_local: [0.0; 3], max_local: [0.2; 3], translation: [0.5, 0.0, 0.0] },
    ];
    let overlaps = solve_mates_and_check_interference(&mut parts, &[AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: 0.01 }]);
    let flat = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 90.0, 0.4);
    let svg = project_orthographic_svg(&pos, &tris, "verify");
    let cad_ok = sk_ok && ft_ok && overlaps.is_empty() && flat > 0.2 && svg.contains("<svg");

    let all_passed = rans_ok && ext_lbm_ok && vlm_ok && cluster_ok && cht_ok && acoustics_ok && emag_ok && opt_ok && cad_ok;
    serde_json::json!({
        "checked": true,
        "all_passed": all_passed,
        "checks": {
            "p4_unstructured_rans_grid_study": rans_ok,
            "p4_external_lbm_bouzidi_les": ext_lbm_ok,
            "p4_viscous_compressible_vlm": vlm_ok,
            "p5_cluster_slab_partition": cluster_ok,
            "p6_conjugate_heat_transfer": cht_ok,
            "p6_acoustics_fwh_helmholtz": acoustics_ok,
            "p6_emag_magnetostatics": emag_ok,
            "p6_opt_lhs_rbf_nsga2": opt_ok,
            "p7_cad_sketch_features_mates": cad_ok,
        }
    })
}

fn cmd_struct_run(scene_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading structures scene {}", scene_file.display()))?;
    let scene = StructScene::from_json_str(&raw)?;
    let out = run_struct_scene(&scene, Some(Path::new("materials")))?;
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn cmd_struct_validate(scene_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading structures scene {}", scene_file.display()))?;
    let scene = StructScene::from_json_str(&raw)?;
    let hash = scene.canonical_hash()?;
    let report = preflight_struct_scene(&scene, Some(Path::new("materials")));
    let first_blocker = report
        .blockers
        .first()
        .map(|b| (b.code.clone(), b.message.clone()));
    let out = serde_json::json!({
        "valid": report.ok,
        "schema_version": scene.schema_version,
        "case_name": scene.case_name,
        "scene_hash": hash,
        "preflight": report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    if let Some((code, message)) = first_blocker {
        anyhow::bail!("structures preflight blocker {code}: {message}");
    }
    Ok(())
}

fn cmd_struct_modal(scene_file: &Path, modes: usize) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading modal scene {}", scene_file.display()))?;
    let scene = StructScene::from_json_str(&raw)?;
    let res = run_modal_analysis(&scene, modes, Some(Path::new("materials")))?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn cmd_struct_thermal(scene_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading thermal scene {}", scene_file.display()))?;
    let scene: ThermalScene = serde_json::from_str(&raw)?;
    let res = run_thermal_analysis(&scene, Some(Path::new("materials")))?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn cmd_struct_buckling(scene_file: &Path, modes: usize) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading buckling scene {}", scene_file.display()))?;
    let scene = StructScene::from_json_str(&raw)?;
    let res = run_linear_buckling(&scene, modes, Some(Path::new("materials")))?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn cmd_struct_fatigue(scene_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading fatigue scene {}", scene_file.display()))?;
    let scene: FatigueScene = serde_json::from_str(&raw)?;
    let res = run_fatigue_analysis(&scene, Some(Path::new("materials")))?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn cmd_struct_fracture(scene_file: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(scene_file)
        .with_context(|| format!("reading fracture scene {}", scene_file.display()))?;
    let scene: FractureScene = serde_json::from_str(&raw)?;
    let res = run_fracture_analysis(&scene, Some(Path::new("materials")))?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn cmd_struct_optimize(nx: usize, ny: usize, vol_frac: f64) -> Result<()> {
    let res = run_simp_mbb_2d(nx, ny, vol_frac, 3.0, 1.5, 25)?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn aircraft_build_report_labels_solid_volume_mass() {
        let root = std::env::temp_dir()
            .join(format!("blackbird_mass_label_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let assembly_path = root.join("assembly.json");
        let mut assembly_file = std::fs::File::create(&assembly_path).unwrap();
        assembly_file
            .write_all(
                br#"{"name":"test-trainer","components":[{"kind":"wing","material":"Al 7075-T6","name":"main_wing","params":{"kind":"wing","span_m":4.0,"root_chord_m":1.0,"tip_chord_m":0.8,"thickness_ratio":0.12,"span_stations":5,"chord_points":12}}]}"#,
            )
            .unwrap();
        drop(assembly_file);
        let out_dir = root.join("out");
        let materials_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials");
        let report =
            cmd_aircraft_build(&assembly_path, &out_dir, Some(&materials_dir)).unwrap();
        assert_eq!(report["mass_basis"], "solid-volume");
        let note = report["mass_note"].as_str().expect("mass_note string");
        assert!(note.contains("solid-volume"), "{note}");
        assert!(note.contains("structural model"), "{note}");
        assert!(report["total_mass_kg"].as_f64().unwrap() > 0.0);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Fixture scene (F12): vlm trainer wing + a mesh declaring group
    /// `solid`, one resolving group selection with an assignment and
    /// one dangling component selection.
    fn f12_fixture_scene_json() -> &'static str {
        r#"{"schema_version":"0.1.0","case_name":"f12_fixture","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"solid_sel","target":{"kind":"physical_group","group":"solid"}},{"name":"ghost_sel","target":{"kind":"aircraft_component","component":"ghost_wing"}}],"material_assignments":[{"selection":"solid_sel","material":"Ti-6Al-4V"}]}"#
    }

    /// Same fixture without the dangling selection: `selection add`
    /// never writes a scene that fails preflight, so the add/remove
    /// round-trip starts from a preflight-clean scene.
    fn f12_clean_fixture_scene_json() -> &'static str {
        r#"{"schema_version":"0.1.0","case_name":"f12_fixture","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"solid_sel","target":{"kind":"physical_group","group":"solid"}}],"material_assignments":[{"selection":"solid_sel","material":"Ti-6Al-4V"}]}"#
    }

    fn f12_temp_dir(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("blackbird_f12_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn selection_list_reports_resolved_flags() {
        let root = f12_temp_dir("list");
        let scene_path = root.join("scene.json");
        std::fs::write(&scene_path, f12_fixture_scene_json()).unwrap();
        let out = cmd_selection_list(&scene_path).unwrap();
        let selections = out["selections"].as_array().unwrap();
        assert_eq!(selections.len(), 2);
        assert_eq!(selections[0]["name"], "solid_sel");
        assert_eq!(selections[0]["resolved"], true);
        assert!(selections[0]["reason"].is_null());
        assert_eq!(selections[0]["material"], "Ti-6Al-4V");
        assert_eq!(selections[1]["name"], "ghost_sel");
        assert_eq!(selections[1]["resolved"], false);
        let reason = selections[1]["reason"].as_str().unwrap();
        assert!(reason.contains("ghost_wing"), "reason: {reason}");
        assert_eq!(out["material_assignments"].as_array().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn selection_add_remove_round_trip() {
        let root = f12_temp_dir("add_remove");
        let scene_path = root.join("scene.json");
        std::fs::write(&scene_path, f12_clean_fixture_scene_json()).unwrap();

        let out = cmd_selection_add(
            &scene_path,
            "wing_sel",
            None,
            Some("main_wing"),
            Some("Al 7075-T6"),
        )
        .unwrap();
        assert_eq!(out["selections"].as_array().unwrap().len(), 2);
        let added = &out["selections"][1];
        assert_eq!(added["name"], "wing_sel");
        assert_eq!(added["resolved"], true);
        assert_eq!(added["material"], "Al 7075-T6");

        let out = cmd_selection_remove(&scene_path, "wing_sel").unwrap();
        assert_eq!(out["selections"].as_array().unwrap().len(), 1);
        // The removed selection's assignment is gone too; the other
        // assignment survives.
        assert_eq!(out["material_assignments"].as_array().unwrap().len(), 1);
        // The removed selection's assignment is gone too.
        assert!(out["material_assignments"]
            .as_array()
            .unwrap()
            .iter()
            .all(|a| a["selection"] != "wing_sel"));

        // Duplicate add fails.
        assert!(cmd_selection_add(&scene_path, "solid_sel", Some("solid"), None, None).is_err());

        // Add with an unknown group fails and leaves the file unchanged.
        let before = std::fs::read(&scene_path).unwrap();
        assert!(cmd_selection_add(&scene_path, "bad_sel", Some("missing"), None, None).is_err());
        assert_eq!(std::fs::read(&scene_path).unwrap(), before);

        // Both/neither target flag fails.
        assert!(
            cmd_selection_add(&scene_path, "x", Some("solid"), Some("main_wing"), None).is_err()
        );
        assert!(cmd_selection_add(&scene_path, "x", None, None, None).is_err());
        // Removing a name that does not exist fails.
        assert!(cmd_selection_remove(&scene_path, "no_such").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn aircraft_build_applies_selection_material_override() {
        let root = f12_temp_dir("build_override");
        let trainer = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("aircraft_trainer")
            .join("scene.json");
        let scene_path = root.join("scene.json");
        std::fs::copy(&trainer, &scene_path).unwrap();
        let materials_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials");

        // Baseline: main_wing carries its own Al 7075-T6 (2810 kg/m3).
        let base =
            cmd_aircraft_build(&scene_path, &root.join("out_base"), Some(&materials_dir)).unwrap();
        let base_wing = base["components"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "main_wing")
            .unwrap();
        assert_eq!(base_wing["material_source"], "component");
        let base_mass = base_wing["mass_kg"].as_f64().unwrap();
        let wing_volume = base_wing["volume_m3"].as_f64().unwrap();
        assert!((base_mass - wing_volume * 2810.0).abs() < 1e-6 * base_mass.max(1.0));

        // Override: selection assigns Ti-6Al-4V (4430 kg/m3) to main_wing.
        cmd_selection_add(
            &scene_path,
            "wing_ti",
            None,
            Some("main_wing"),
            Some("Ti-6Al-4V"),
        )
        .unwrap();
        let report =
            cmd_aircraft_build(&scene_path, &root.join("out"), Some(&materials_dir)).unwrap();
        let components = report["components"].as_array().unwrap();
        let wing = components
            .iter()
            .find(|c| c["name"] == "main_wing")
            .unwrap();
        assert_eq!(wing["material_source"], "selection:wing_ti");
        let mass = wing["mass_kg"].as_f64().unwrap();
        assert!((mass - wing_volume * 4430.0).abs() < 1e-6 * mass.max(1.0));
        assert!(
            mass > base_mass,
            "Ti is denser than Al: {mass} vs {base_mass}"
        );
        assert_eq!(wing["material_density_kg_m3"], 4430.0);
        // A component without an assignment keeps "component".
        let fuselage = components.iter().find(|c| c["name"] == "fuselage").unwrap();
        assert_eq!(fuselage["material_source"], "component");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mesh_generate_echoes_group_assignment() {
        if std::process::Command::new("gmsh")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping mesh generate CLI test: gmsh not installed");
            return;
        }
        let root = f12_temp_dir("mesh_echo");
        let scene_path = root.join("scene.json");
        std::fs::write(&scene_path, f12_fixture_scene_json()).unwrap();
        let receipt = mesh_generate_from_scene(&scene_path, &root.join("out")).unwrap();
        assert_eq!(receipt.node_count, 341);
        assert_eq!(receipt.element_count, 1140);
        assert_eq!(
            receipt.material_assignments,
            vec![("solid_sel".to_string(), "Ti-6Al-4V".to_string())]
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
