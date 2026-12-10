//! Distributed MPI-style rank communication, recursive coordinate bisection
//! (RCB) domain decomposition, multi-GPU adapter pooling, and HPC case export.

pub mod comm;
pub mod export;
pub mod partition;

pub use comm::{MultiGpuInventory, RankCommunicator, ThreadRankTeam, probe_multi_gpu_inventory};
pub use export::export_su2_case;
pub use partition::{LbmSlab, MeshPartition, partition_lbm_slabs, partition_mesh_rcb};
