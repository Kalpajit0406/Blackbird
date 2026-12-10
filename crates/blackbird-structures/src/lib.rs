//! Project Blackbird — Structural FEA, Particles, and Design Optimization.
//!
//! Depends only on `blackbird-core` and `blackbird-cad` (one-way coupling from
//! aero via saved pressure/Cp files). Uses `faer` for linear/eigen solves.

pub mod assemble;
pub mod buckling;
pub mod composites;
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

pub use material::{Appearance, MaterialError, MaterialRecord, list_materials, load_material};
pub use mesh::{
    ElementKind, ElementRecord, MeshError, MeshValidationReport, StructMesh, generate_hex8_box,
    load_gmsh_msh2, parse_gmsh_msh2, run_gmsh_external,
};
pub use preflight::preflight_struct_scene;
pub use recover::{
    RecoverError, StructAnalysisKind, StructReceipt, StructResults, StructRunOutput, StructScene,
    run_struct_scene,
};
pub use verify::{StructGateResult, StructVerificationReport, run_structures_verification};
