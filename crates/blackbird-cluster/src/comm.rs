//! MPI-style rank communicator abstraction (`RankCommunicator`), in-process
//! multi-threaded rank team (`ThreadRankTeam`), and multi-GPU adapter inventory.

use std::sync::{Arc, Barrier, Mutex};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ClusterError {
    #[error("rank {0} out of bounds for size {1}")]
    InvalidRank(usize, usize),
    #[error("communication channel closed")]
    ChannelClosed,
}

pub trait RankCommunicator: Send + Sync {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    fn send_f64(&self, dst_rank: usize, tag: u32, data: &[f64]) -> Result<(), ClusterError>;
    fn recv_f64(&self, src_rank: usize, tag: u32) -> Result<Vec<f64>, ClusterError>;
    fn all_reduce_sum_f64(&self, local: f64) -> Result<f64, ClusterError>;
    fn barrier(&self);
}

type MailboxQueue = Mutex<Vec<(usize, u32, Vec<f64>)>>;

struct SharedBus {
    size: usize,
    barrier: Barrier,
    mailboxes: Vec<MailboxQueue>,
    reduce_slots: Mutex<Vec<f64>>,
}

/// Deterministic in-process MPI-style rank communicator backed by threads + shared bus.
pub struct ThreadRankTeam {
    rank: usize,
    bus: Arc<SharedBus>,
}

impl ThreadRankTeam {
    pub fn new_team(size: usize) -> Vec<Self> {
        let n = size.max(1);
        let mailboxes = (0..n).map(|_| Mutex::new(Vec::new())).collect();
        let bus = Arc::new(SharedBus {
            size: n,
            barrier: Barrier::new(n),
            mailboxes,
            reduce_slots: Mutex::new(vec![0.0; n]),
        });
        (0..n)
            .map(|rank| Self {
                rank,
                bus: Arc::clone(&bus),
            })
            .collect()
    }
}

impl RankCommunicator for ThreadRankTeam {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.bus.size
    }

    fn send_f64(&self, dst_rank: usize, tag: u32, data: &[f64]) -> Result<(), ClusterError> {
        if dst_rank >= self.bus.size {
            return Err(ClusterError::InvalidRank(dst_rank, self.bus.size));
        }
        let mut mb = self.bus.mailboxes[dst_rank]
            .lock()
            .map_err(|_| ClusterError::ChannelClosed)?;
        mb.push((self.rank, tag, data.to_vec()));
        Ok(())
    }

    fn recv_f64(&self, src_rank: usize, tag: u32) -> Result<Vec<f64>, ClusterError> {
        if src_rank >= self.bus.size {
            return Err(ClusterError::InvalidRank(src_rank, self.bus.size));
        }
        loop {
            {
                let mut mb = self.bus.mailboxes[self.rank]
                    .lock()
                    .map_err(|_| ClusterError::ChannelClosed)?;
                if let Some(pos) = mb.iter().position(|(s, t, _)| *s == src_rank && *t == tag) {
                    let (_, _, buf) = mb.remove(pos);
                    return Ok(buf);
                }
            }
            std::thread::yield_now();
        }
    }

    fn all_reduce_sum_f64(&self, local: f64) -> Result<f64, ClusterError> {
        {
            let mut slots = self.bus.reduce_slots.lock().map_err(|_| ClusterError::ChannelClosed)?;
            slots[self.rank] = local;
        }
        self.bus.barrier.wait();
        let sum = {
            let slots = self.bus.reduce_slots.lock().map_err(|_| ClusterError::ChannelClosed)?;
            slots.iter().sum()
        };
        self.bus.barrier.wait();
        Ok(sum)
    }

    fn barrier(&self) {
        self.bus.barrier.wait();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiGpuInventory {
    pub adapter_names: Vec<String>,
    pub hardware_gpu_count: usize,
}

/// Enumerates all `wgpu` adapters on the host for multi-GPU slab dispatch.
pub fn probe_multi_gpu_inventory() -> MultiGpuInventory {
    let instance = wgpu::Instance::default();
    let adapters = blackbird_gpu::block_on_ready(instance.enumerate_adapters(wgpu::Backends::all()));
    let mut adapter_names = Vec::new();
    let mut hardware_gpu_count = 0usize;
    for a in adapters {
        let info = a.get_info();
        if matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ) {
            hardware_gpu_count += 1;
        }
        adapter_names.push(format!("{} ({:?})", info.name, info.device_type));
    }
    MultiGpuInventory {
        adapter_names,
        hardware_gpu_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::{partition_lbm_slabs, partition_mesh_rcb};

    #[test]
    fn four_rank_halo_exchange_matches_serial_diffusion() {
        let nx = 32usize;
        let steps = 40usize;
        let alpha = 0.2_f64;

        // Serial reference: 1D periodic heat diffusion
        let mut u_ref: Vec<f64> = (0..nx).map(|i| (2.0 * std::f64::consts::PI * i as f64 / nx as f64).sin()).collect();
        let mut u_next = vec![0.0_f64; nx];
        for _ in 0..steps {
            for i in 0..nx {
                let l = u_ref[(i + nx - 1) % nx];
                let r = u_ref[(i + 1) % nx];
                u_next[i] = u_ref[i] + alpha * (l - 2.0 * u_ref[i] + r);
            }
            u_ref.copy_from_slice(&u_next);
        }
        let serial_sum: f64 = u_ref.iter().map(|v| v * v).sum();

        // 4-rank distributed execution via ThreadRankTeam + LbmSlab
        let slabs = partition_lbm_slabs(nx, 1, 1, 4);
        let team = ThreadRankTeam::new_team(4);
        let handles: Vec<_> = team
            .into_iter()
            .zip(slabs)
            .map(|(comm, slab)| {
                let u_init = (slab.x_start..slab.x_end)
                    .map(|i| (2.0 * std::f64::consts::PI * i as f64 / nx as f64).sin())
                    .collect::<Vec<_>>();
                std::thread::spawn(move || {
                    let mut u = u_init;
                    let n_loc = u.len();
                    let mut un = vec![0.0_f64; n_loc];
                    for s in 0..steps {
                        let tag = s as u32;
                        comm.send_f64(slab.left_neighbor, tag * 2, &[u[0]]).unwrap();
                        comm.send_f64(slab.right_neighbor, tag * 2 + 1, &[u[n_loc - 1]]).unwrap();
                        let halo_r = comm.recv_f64(slab.right_neighbor, tag * 2).unwrap()[0];
                        let halo_l = comm.recv_f64(slab.left_neighbor, tag * 2 + 1).unwrap()[0];
                        for i in 0..n_loc {
                            let l = if i == 0 { halo_l } else { u[i - 1] };
                            let r = if i + 1 == n_loc { halo_r } else { u[i + 1] };
                            un[i] = u[i] + alpha * (l - 2.0 * u[i] + r);
                        }
                        u.copy_from_slice(&un);
                    }
                    let local_e: f64 = u.iter().map(|v| v * v).sum();
                    (comm.all_reduce_sum_f64(local_e).unwrap(), u)
                })
            })
            .collect();

        let mut dist_full = Vec::with_capacity(nx);
        let mut global_sum = 0.0;
        for h in handles {
            let (s, part) = h.join().unwrap();
            global_sum = s;
            dist_full.extend(part);
        }
        assert!((global_sum - serial_sum).abs() < 1e-12);
        for (a, b) in dist_full.iter().zip(u_ref.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // Also verify RCB mesh partitioning balance
        let pts: Vec<[f64; 3]> = (0..100).map(|i| [i as f64 * 0.1, (i % 5) as f64, 0.0]).collect();
        let part = partition_mesh_rcb(&pts, 4);
        assert_eq!(part.part_counts, vec![25, 25, 25, 25]);
    }
}
