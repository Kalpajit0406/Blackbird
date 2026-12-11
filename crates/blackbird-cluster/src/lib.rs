//! Distributed MPI-style rank communication, recursive coordinate bisection
//! (RCB) domain decomposition, multi-GPU adapter pooling, and HPC case export.

pub mod comm;
pub mod export;
pub mod job9;
pub mod partition;
pub mod truth;

pub use comm::{MultiGpuInventory, RankCommunicator, ThreadRankTeam, probe_multi_gpu_inventory};
pub use export::{export_su2_case, export_su2_case_with_temperature};
pub use job9::{
    Job9Report, SlabDiffusionResult, export_field_vtk, parse_field_vtk_scalars,
    run_job9_report, run_slab_diffusion,
};
pub use partition::{LbmSlab, MeshPartition, partition_lbm_slabs, partition_mesh_rcb};
pub use truth::{TruthReport, TruthRow, run_truth_sweep};
