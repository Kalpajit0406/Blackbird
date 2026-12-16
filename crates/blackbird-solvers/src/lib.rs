//! Aerodynamic & fluid dynamics solvers for Project Blackbird:
//! - Phase 0: 2D linear-vorticity panel method + integral boundary layer (`panel_2d`)
//! - Phase 0: NeuralFoil MLP second opinion (`neuralfoil`)
//! - Phase 0: Canonical verification suite (`verify`)

pub mod acoustics;
pub mod aircraft;
pub mod avl;
pub mod cht;
pub mod compressible;
pub mod d2q9_mrt;
pub mod demo;
pub mod extension;
pub mod gust;
pub mod hook_wire;
pub mod lbm;
pub mod mrt_run;
pub mod neuralfoil;
pub mod panel_2d;
pub mod propulsion;
pub mod rans;
pub mod scene_run;
pub mod solver_closure;
pub mod structures;
pub mod trim;
pub mod unstructured_rans;
pub mod unsteady;
pub mod verify;
pub mod vlm;

pub use aircraft::{
    AircraftSolverError, aircraft_to_propeller_config, aircraft_to_vlm_config,
    assembly_freestream_m_s, assembly_mean_chord_m, mean_aerodynamic_chord_m,
};
pub use avl::{
    AvlBody, AvlControl, AvlError, AvlFile, AvlSection, AvlSurface, avl_solve_json,
    avl_to_vlm_config, avl_to_vlm_stations, emit_avl, parse_avl,
};
pub use compressible::{
    Boundary1d, CompressibleError, Conserved, DEFAULT_CFL, Euler1dConfig, Euler1dSnapshot,
    Euler1dSolver, GAMMA_AIR, IdealGas, Primitive, Quasi1dArea, R_AIR_J_PER_KG_K, RiemannStar,
    exact_riemann_sample, exact_riemann_star, hllc_flux, run_1d_euler,
};
pub use demo::{
    DEMO_SOLVER_NAMES, DemoSolverOutcome, DemoSuiteResult, run_demo_suite,
    run_demo_suite_selected, validate_demo_selection,
};
pub use gust::{DrydenConfig, DrydenGustFilter, GustError, MIN_DRYDEN_AIRSPEED_M_S};
pub use d2q9_mrt::{
    d2q9_weights, mrt_rates, mrt_viscosity, poiseuille_profile, poiseuille_umax,
    run_d2q9_channel,
};
pub use lbm::{
    LatticeField, LbmPoiseuilleStepper, init_solver_rayon_pool, solve_lbm_poiseuille_cpu,
    solve_lbm_poiseuille_cpu_cancellable,
};
pub use mrt_run::run_mrt_channel;
pub use neuralfoil::{NeuralFoilPrediction, NeuralFoilSurrogate};
pub use panel_2d::{
    Panel2dConfig, Panel2dResult, solve_airfoil_2d, solve_airfoil_2d_with_hooks,
};
pub use propulsion::{
    BemtResult, MIN_FREESTREAM_M_S, PropellerConfig, PropulsionError, PropwashWingResult,
    solve_bemt_actuator_disk, solve_propwash_vlm,
};
pub use extension::{
    builtin_solver_address, parse_solver_answer, ExtensionSolverOutcome, SceneExtensionHost,
};
pub use scene_run::{
    ProgressEvent, SceneRunError, SceneRunOutput, build_receipt, gpu_lbm_params, load_airfoil,
    run_scene, run_scene_cancellable, run_scene_with_events, run_scene_with_host,
};
pub use structures::{
    StructuresError, parse_struct_scene, preflight_scene, run_structures_scene,
    structures_materials_dir,
};
pub use hook_wire::{HookAddresses, HookId, HostHooks, resolve_hook_addresses};
pub use solver_closure::{
    HookError, IblTransitionHook, IblTransitionPoint, Panel2dHooks, PostStallEdit, PostStallHook,
    PostStallPoint, PropulsionHooks, RansHooks, StationIncidenceHook, StationIncidencePoint,
    TransitionDecision, TurbulenceClosureEdit, TurbulenceClosureHook, TurbulenceClosurePoint,
    VlmHooks, WakeVelocityEdit, WakeVelocityHook, WakeVelocityPoint, WallLawEdit, WallLawHook,
    WallLawPoint, require_at_least, require_finite, require_span,
};
pub use unstructured_rans::{
    GridStudyVerdict, UnstructuredRansConfig, UnstructuredRansError, UnstructuredRansResult,
    grid_study_verdict, solve_unstructured_rans, solve_unstructured_rans_cancellable,
    solve_unstructured_rans_cancellable_with_hooks, solve_unstructured_rans_with_hooks,
};
pub use verify::{
    run_airfoil_gates, run_canonical_verification, run_canonical_verification_cases,
    run_rigid_verification, run_rigid_verification_cases, run_scene_verification,
    run_scene_verification_cases, AirfoilGateResult, VerificationReport, CANONICAL_CASE_IDS,
    RIGID_CASE_IDS, SCENE_CASE_IDS,
};
pub use vlm::{
    VLM_SIDESLIP_BAND_DEG, VlmError, VlmGust, VlmResult, VlmStation, VlmWingConfig,
    solve_vlm_wing, solve_vlm_wing_with_gust, solve_vlm_wing_with_options,
    solve_vlm_wing_with_sideslip, solve_vlm_wing_with_sideslip_and_hooks,
    solve_vlm_wing_with_station_incidence, solve_vlm_wing_with_stations,
    stations_from_planform,
};
