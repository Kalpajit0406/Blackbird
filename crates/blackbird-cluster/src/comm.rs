//! MPI-style rank communicator abstraction (`RankCommunicator`), in-process
//! multi-threaded rank team (`ThreadRankTeam`), and multi-GPU adapter inventory.

use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// How long a blocking receive waits before it reports a timeout.
///
/// A message-passing receive that never times out turns one lost message into
/// a silent hang at 100% CPU. The default is generous enough that a slow
/// neighbour is not an error, but finite so a broken halo exchange fails.
pub const DEFAULT_RECV_TIMEOUT: Duration = Duration::from_secs(30);

/// Upper bound on queued messages per mailbox, so a receiver that stops
/// draining cannot grow the sender's memory without limit.
pub const MAX_QUEUED_MESSAGES: usize = 4096;

#[derive(Debug, Error)]
pub enum ClusterError {
    #[error("rank {0} out of bounds for size {1}")]
    InvalidRank(usize, usize),
    #[error("communication channel closed")]
    ChannelClosed,
    #[error(
        "rank {rank} waited {waited_ms} ms for tag {tag} from rank {src_rank} and gave up \
         (no message arrived; the peer is not sending this tag)"
    )]
    RecvTimeout {
        rank: usize,
        src_rank: usize,
        tag: u32,
        waited_ms: u128,
    },
    #[error(
        "mailbox for rank {0} holds {1} queued messages (limit {MAX_QUEUED_MESSAGES}); \
         the receiver is not draining its mailboxes"
    )]
    MailboxFull(usize, usize),
    #[error("SU2 export refused '{field}' = {value}")]
    BadSu2Input { field: &'static str, value: f64 },
    /// The case name is a string, so it cannot be reported through
    /// `BadSu2Input { value: f64 }` without inventing a NaN for it.
    #[error("SU2 export refused an empty case name")]
    EmptySu2CaseName,
    #[error("{field} has {got} entries, expected {expected}")]
    LengthMismatch {
        field: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("VTK field export refused a non-finite sample at index {0}")]
    NonFiniteFieldSample(usize),
    /// A VTK text block could not be parsed back. Distinct from
    /// `NonFiniteFieldSample`: the text is malformed, not merely non-finite.
    #[error("VTK field parse failed: {0}")]
    VtkParse(String),
    /// A halo message carried no sample, so the neighbour protocol broke.
    #[error("halo message for tag {0} was empty")]
    EmptyHalo(u32),
    /// A slab worker thread panicked instead of reporting an error.
    #[error("slab worker thread panicked")]
    WorkerPanicked,
}

pub trait RankCommunicator: Send + Sync {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    fn send_f64(&self, dst_rank: usize, tag: u32, data: &[f64]) -> Result<(), ClusterError>;
    /// Blocking receive with the default timeout ([`DEFAULT_RECV_TIMEOUT`]).
    fn recv_f64(&self, src_rank: usize, tag: u32) -> Result<Vec<f64>, ClusterError> {
        self.recv_f64_timeout(src_rank, tag, DEFAULT_RECV_TIMEOUT)
    }
    /// Blocking receive that gives up after `timeout` and names what it waited for.
    fn recv_f64_timeout(
        &self,
        src_rank: usize,
        tag: u32,
        timeout: Duration,
    ) -> Result<Vec<f64>, ClusterError>;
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
    /// Builds exactly `size` ranks that share one bus.
    ///
    /// `size` is returned as asked: a request for 0 ranks gives an empty team, not
    /// a silent one-rank team. A one-rank team is a legal single-process
    /// communicator (every collective is a local reduction), so the distinction
    /// matters when a decomposition came back with fewer slabs than ranks were
    /// asked for.
    pub fn new_team(size: usize) -> Vec<Self> {
        if size == 0 {
            return Vec::new();
        }
        let n = size;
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

    /// Number of messages waiting in this rank's mailbox (diagnostics only).
    pub fn queued_messages(&self) -> Result<usize, ClusterError> {
        let mb = self.bus.mailboxes[self.rank]
            .lock()
            .map_err(|_| ClusterError::ChannelClosed)?;
        Ok(mb.len())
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
        if mb.len() >= MAX_QUEUED_MESSAGES {
            return Err(ClusterError::MailboxFull(dst_rank, mb.len()));
        }
        mb.push((self.rank, tag, data.to_vec()));
        Ok(())
    }

    fn recv_f64_timeout(
        &self,
        src_rank: usize,
        tag: u32,
        timeout: Duration,
    ) -> Result<Vec<f64>, ClusterError> {
        if src_rank >= self.bus.size {
            return Err(ClusterError::InvalidRank(src_rank, self.bus.size));
        }
        let start = Instant::now();
        let mut spins = 0u32;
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
            // Spin briefly for the common case, then sleep so a lost message
            // costs no CPU while it waits out the timeout.
            if spins < 1_000 {
                spins += 1;
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
            if start.elapsed() >= timeout {
                return Err(ClusterError::RecvTimeout {
                    rank: self.rank,
                    src_rank,
                    tag,
                    waited_ms: start.elapsed().as_millis(),
                });
            }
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

    #[test]
    fn recv_reports_a_missing_message_instead_of_hanging() {
        let team = ThreadRankTeam::new_team(2);
        // Nothing was ever sent, so this used to spin forever.
        let err = team[1]
            .recv_f64_timeout(0, 7, Duration::from_millis(20))
            .unwrap_err();
        match err {
            ClusterError::RecvTimeout { rank, src_rank, tag, .. } => {
                assert_eq!((rank, src_rank, tag), (1, 0, 7));
            }
            other => panic!("expected RecvTimeout, got {other:?}"),
        }

        // The message that IS sent is still delivered on the right tag.
        team[0].send_f64(1, 7, &[1.5, -2.5]).unwrap();
        let got = team[1].recv_f64(0, 7).unwrap();
        assert_eq!(got, vec![1.5, -2.5]);
        assert_eq!(team[1].queued_messages().unwrap(), 0);
    }

    #[test]
    fn a_full_mailbox_is_refused_instead_of_growing_without_limit() {
        let team = ThreadRankTeam::new_team(2);
        for i in 0..MAX_QUEUED_MESSAGES {
            team[0].send_f64(1, i as u32, &[i as f64]).unwrap();
        }
        match team[0].send_f64(1, 99_999, &[0.0]) {
            Err(ClusterError::MailboxFull(rank, len)) => {
                assert_eq!(rank, 1);
                assert_eq!(len, MAX_QUEUED_MESSAGES);
            }
            other => panic!("expected MailboxFull, got {other:?}"),
        }
    }

    #[test]
    fn a_zero_rank_team_is_empty_rather_than_silently_one_rank() {
        // `size.max(1)` used to answer a request for 0 ranks with a 1-rank team,
        // which is a different communicator than the caller asked for.
        assert!(ThreadRankTeam::new_team(0).is_empty());
        assert_eq!(ThreadRankTeam::new_team(1).len(), 1);
        assert_eq!(ThreadRankTeam::new_team(3).len(), 3);
    }

    #[test]
    fn all_reduce_gives_every_rank_the_global_sum() {
        let team = ThreadRankTeam::new_team(4);
        let handles: Vec<_> = team
            .into_iter()
            .map(|comm| {
                std::thread::spawn(move || {
                    comm.all_reduce_sum_f64((comm.rank() + 1) as f64).unwrap()
                })
            })
            .collect();
        let sums: Vec<f64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        // Every rank must see 1+2+3+4, not its own contribution.
        assert_eq!(sums, vec![10.0, 10.0, 10.0, 10.0]);
    }
}
