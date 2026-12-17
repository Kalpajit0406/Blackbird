//! Core domain types for Project Blackbird:
//! - ISA + delta-ISA atmosphere with distinct geometric, pressure, and density altitudes
//! - Airfoil geometry (NACA 4-digit, UIUC .dat, Kulfan CST parameterization)
//! - Versioned scene JSON, canonical SHA-256 hashing, run receipts, and .jsonl journal
//! - VRAM budget governor for the RTX 3050 6 GB (5,233 MB usable / 5,000 MB hard ceiling)

pub mod aircraft;
pub mod cancel;
pub mod design_study;
pub mod airfoil;
pub mod atmosphere;
pub mod flight;
pub mod governor;
pub mod ground;
pub mod lattice;
pub mod named_selection;
pub mod preflight;
pub mod preferences;
pub mod project;
pub mod reference_data;
pub mod scene;
pub mod solar;
pub mod suspension;
pub mod verify_groups;
pub mod wind;

pub use cancel::CancelToken;
pub use aircraft::{
    AircraftAssembly, AircraftComponent, AircraftError, ComponentKind, ComponentParams,
    EngineKind, JetNumbers, NacelleNumbers, PropellerNumbers, WingDerivedGeometry,
};
pub use design_study::{
    design_parameter_value, set_design_parameter, validate_sample_geometry, validate_study,
    DesignField, DesignIssue, DesignSampling, DesignStudy, DesignStudyError, DesignVariable,
    DESIGN_OUTPUT_KEYS, DESIGN_STUDY_SCHEMA_VERSION, MAX_DESIGN_SAMPLES, MAX_SWEEP_LEVELS,
    WING_DESIGN_FIELDS,
};

pub use airfoil::{Airfoil, CstAirfoil};
pub use atmosphere::{AtmosphereCondition, AtmosphereState};
pub use flight::{
    evaluate_aero, AeroDerivativeTable, AeroForces, Attitude, ControlInputs, ControlStep,
    ControlSurface, FlightDerivative, FlightEnvironment, FlightError, FlightModel, FlightState,
    MassProperties, PropulsionModel, SimpleEngine, TrimResult, FLIGHT_GRAVITY_M_S2,
};
pub use governor::{AllocationPlan, GovernorError, HardwareTier, VramBudget};
pub use named_selection::{
    selection_list_json, selection_target_problem, MaterialAssignment, NamedSelection,
    SelectionTarget,
};
pub use preflight::{
    preflight, preflight_with_extensions, PreflightHook, PreflightIssue, PreflightReport,
};
pub use project::{
    Project, ProjectError, ProjectLoadReport, ProjectRunRef, ProjectSettings, UiState,
};
pub use preferences::{Preferences, PreferencesError, Units};
pub use reference_data::{
    load_reference_manifest, load_xfoil_ref, validate_reference_library,
    xfoil_point_at_alpha, ReferenceEntry, ReferenceEntryReport, ReferenceKind,
    ReferenceLibraryReport, ReferenceManifest, XfoilRefPoint, XfoilRefTable,
};
pub use scene::{sha256_hex, AirfoilSource};
// The receipt carries these, so anyone who holds a `RunReceipt` can read
// what edited a run's numbers without taking a dependency on the ABI crate
// themselves. `blackbird-solvers` builds the receipt and uses these names.
pub use blackbird_ext_abi::{AppliedCapability, AppliedExtension};
pub use scene::{
    CaseScene, ChtParams, GateNote, HeadlineCoefficients, JournalEntry, LbmParams, MeshPhysicalGroup,
    MeshSizeField, LightingSpec, MeshSpec, OperatingPoint, PropellerParams, RansGeometry,
    RansModelChoice, RansParams, RansWallFunction, RigidBodySpec, RigidParams, RigidShapeSpec,
    RunReceipt, WorkerIdentity,
    SceneError, SceneExtensionPin, SolverChoice, TerrainSpec, UnsteadyParams, WindSpec, WingConfig,
    WIND_MAX_TURBULENCE_INTENSITY, ATTACHED_FLOW_BAND_DEG,
};
pub use verify_groups::VerifyGroup;
pub use wind::{ShearLaw, Spectrum, WindConfig, WindField};
pub use suspension::{
    half_car_step, quarter_car_step, HalfCarParams, HalfCarState, HalfCarTyres, OleoGear,
    OleoState, QuarterCarParams, QuarterCarState, SuspensionError, STANDARD_GRAVITY_M_S2,
};
pub use ground::{
    bekker_pressure, evaluate_contact, janosi_traction, orographic_incidence_rad,
    orographic_slope_decay, sinkage_for_load, ContactResult, GroundMaterial, Terrain,
};
