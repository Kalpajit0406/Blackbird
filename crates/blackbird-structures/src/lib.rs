//! Project Blackbird — Structural FEA, Particles, and Design Optimization.
//!
//! Depends only on `blackbird-core` and `blackbird-cad` (one-way coupling from
//! aero via saved pressure/Cp files). Uses `faer` for linear/eigen solves.

pub mod assemble;
pub mod buckling;
pub mod composites;
pub mod constitutive;
pub mod dynamics;
pub mod element;
pub mod explicit;
pub mod fatigue;
pub mod fracture;
pub mod material;
pub mod mesh;
pub mod nonlinear;
pub mod optimize;
pub mod particles;
pub mod preflight;
pub mod recover;
pub mod solve;
pub mod thermal;
pub mod verify;
pub mod volmesh;

pub use material::{
    Appearance, MATERIAL_SHIFT_MAX_ABS_K, MaterialError, MaterialRecord, TemperatureShift,
    list_materials, load_material,
};
pub use constitutive::{CurveBranch, StressStrainCurve, StressStrainPoint};
pub use mesh::{
    ElementKind, ElementRecord, MeshError, MeshReceipt, MeshValidationReport, StructMesh,
    GMSH_PINNED_VERSION, generate_box_geo, generate_hex8_box, generate_mesh, gmsh_version,
    load_gmsh_msh2, parse_gmsh_msh2, physical_groups_of, run_gmsh_external,
    verify_physical_groups,
};
pub use preflight::preflight_struct_scene;
pub use recover::{
    RecoverError, StructAnalysisKind, StructReceipt, StructResults, StructRunOutput, StructScene,
    run_struct_scene,
};
pub use verify::{StructGateResult, StructVerificationReport, run_structures_verification};
pub use volmesh::{generate_volume_mesh, generate_volume_mesh_from_file};
