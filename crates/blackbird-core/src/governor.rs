//! VRAM / Memory Budget Governor for all hardware tiers:
//! - Discrete GPU (RTX 3050 6 GB): 5,233 MB usable, 5,000 MB hard limit
//! - Integrated GPU (shared system RAM): pool = min(25% RAM, 4 GB), single-run cap ~2 GB on 16 GB
//! - CPU Fallback & Software/Lavapipe: bounded host RAM + buffer chunking

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// VRAM the reference card advertises in total (6 GB GDDR6 = 6,144 MiB).
/// `nvidia-smi --query-gpu=memory.total` reports this, not the usable pool.
pub const DEFAULT_TOTAL_VRAM_MB: u64 = 6_144;
pub const DEFAULT_USABLE_VRAM_MB: u64 = 5_233;
pub const DEFAULT_HARD_LIMIT_MB: u64 = 5_000;
pub const DEFAULT_BUFFER_BINDING_CAP_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTier {
    DiscreteGpu,
    IntegratedGpu,
    CpuFallback,
    SoftwareFallback,
}

#[derive(Debug, Error, Serialize, Deserialize)]
pub enum GovernorError {
    #[error(
        "VRAM/memory budget exceeded on {tier:?}: requested {requested_mb:.1} MB > limit {limit_mb:.1} MB \
         (shortfall {shortfall_mb:.1} MB). Max fitting cells: {max_fitting_cells} \
         (suggested uniform cubic grid: {suggested_cubic_dim}^3)"
    )]
    VramExceeded {
        tier: HardwareTier,
        requested_mb: f64,
        limit_mb: f64,
        shortfall_mb: f64,
        max_fitting_cells: u64,
        suggested_cubic_dim: u64,
    },
    #[error("invalid lattice dimension or bytes_per_cell == 0")]
    InvalidDimensions,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VramBudget {
    pub tier: HardwareTier,
    pub usable_vram_mb: u64,
    pub hard_limit_mb: u64,
    pub max_storage_binding_bytes: u64,
    pub allocated_bytes: u64,
}

impl Default for VramBudget {
    fn default() -> Self {
        Self {
            tier: HardwareTier::DiscreteGpu,
            usable_vram_mb: DEFAULT_USABLE_VRAM_MB,
            hard_limit_mb: DEFAULT_HARD_LIMIT_MB,
            max_storage_binding_bytes: DEFAULT_BUFFER_BINDING_CAP_BYTES,
            allocated_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllocationPlan {
    pub tier: HardwareTier,
    pub total_cells: u64,
    pub bytes_per_cell: u64,
    pub requested_bytes: u64,
    pub requested_mb: f64,
    pub hard_limit_mb: u64,
    pub headroom_mb: f64,
    pub num_chunks: u64,
    pub chunk_bytes: u64,
}

impl VramBudget {
    /// Budget for a discrete GPU from the card's **advertised total** VRAM.
    ///
    /// `nvidia-smi --query-gpu=memory.total` reports the card's total, not what
    /// a compute allocation may take: the desktop compositor and the driver
    /// hold the rest. The reference card advertises 6,144 MiB and is budgeted at
    /// 5,233 MB usable with a 5,000 MB hard ceiling, so this applies the same
    /// two reservations to whatever total it is given:
    ///
    /// ```text
    /// usable = total * DEFAULT_USABLE_VRAM_MB / DEFAULT_TOTAL_VRAM_MB
    /// hard   = usable * DEFAULT_HARD_LIMIT_MB  / DEFAULT_USABLE_VRAM_MB
    /// ```
    ///
    /// Passing the total straight through would have handed this 6 GB card an
    /// 5,870 MB ceiling -- 430 MB into memory the compositor is using -- while
    /// the documented ceiling is 5,000 MB. A 24 GB card now gets ~19.5 GB
    /// instead of inheriting a 6 GB card's ceiling.
    ///
    /// A caller that has *not* measured the card must not call this: use
    /// [`VramBudget::default`] and label the number as assumed. See
    /// `blackbird_gpu::VramSource`.
    pub fn for_discrete_gpu(advertised_total_vram_mb: u64) -> Self {
        if advertised_total_vram_mb == 0 {
            return Self::default();
        }
        let usable = (advertised_total_vram_mb as u128 * DEFAULT_USABLE_VRAM_MB as u128
            / DEFAULT_TOTAL_VRAM_MB as u128) as u64;
        let usable = usable.max(1);
        let hard = (usable as u128 * DEFAULT_HARD_LIMIT_MB as u128
            / DEFAULT_USABLE_VRAM_MB as u128) as u64;
        Self {
            tier: HardwareTier::DiscreteGpu,
            usable_vram_mb: usable,
            hard_limit_mb: hard.max(1),
            max_storage_binding_bytes: DEFAULT_BUFFER_BINDING_CAP_BYTES,
            allocated_bytes: 0,
        }
    }

    /// Budget for an integrated GPU sharing system RAM (`min(25% RAM, 4096 MB)`,
    /// with a single-run cap of `min(12.5% RAM, 4096 MB)` so 16 GB machines cap at 2,048 MB).
    pub fn for_integrated_gpu(system_ram_mb: u64, max_storage_binding_bytes: u64) -> Self {
        let pool_mb = (system_ram_mb / 4).min(4_096);
        // No minimum single-run cap. The old `.max(256)` claimed 256 MB on a
        // machine whose whole pool was 128 MB, so the hard limit exceeded the
        // pool it comes from -- a budget for memory that does not exist. `min`
        // against the pool is the only bound the measurement supports.
        let single_run_mb = (system_ram_mb / 8).min(pool_mb);
        Self {
            tier: HardwareTier::IntegratedGpu,
            usable_vram_mb: pool_mb,
            hard_limit_mb: single_run_mb,
            max_storage_binding_bytes: max_storage_binding_bytes.max(1024 * 1024),
            allocated_bytes: 0,
        }
    }

    pub fn for_software_fallback(max_storage_binding_bytes: u64) -> Self {
        Self {
            tier: HardwareTier::SoftwareFallback,
            usable_vram_mb: 1_024,
            hard_limit_mb: 512,
            max_storage_binding_bytes: max_storage_binding_bytes.max(1024 * 1024),
            allocated_bytes: 0,
        }
    }

    pub fn for_cpu_fallback(system_ram_mb: u64) -> Self {
        // A quarter of measured RAM, capped at the documented 4 GB planning
        // figure and **not** floored. `.clamp(512, 4_096)` handed a machine that
        // reported less than 2 GB (or that could not be measured at all) a 512 MB
        // budget -- more than a quarter of its memory -- and the governor would
        // then admit a lattice the machine cannot hold. A small honest number is
        // better than a large invented one: `check_lattice` refuses what does not
        // fit and names the largest cube that does.
        let cap = (system_ram_mb / 4).min(4_096);
        Self {
            tier: HardwareTier::CpuFallback,
            usable_vram_mb: cap,
            hard_limit_mb: cap,
            max_storage_binding_bytes: 1024 * 1024 * 1024,
            allocated_bytes: 0,
        }
    }

    /// Remaining byte limit after already-tracked allocations.
    pub fn limit_bytes(&self) -> u64 {
        (self.hard_limit_mb * 1024 * 1024).saturating_sub(self.allocated_bytes)
    }

    /// Maximum number of cells that fit at `bytes_per_cell` (0 if invalid).
    pub fn max_fitting_cells(&self, bytes_per_cell: u64) -> u64 {
        if bytes_per_cell == 0 {
            return 0;
        }
        self.limit_bytes() / bytes_per_cell
    }

    /// Largest uniform cubic dimension whose cube fits at `bytes_per_cell`.
    /// Exact integer cube root of [`Self::max_fitting_cells`].
    pub fn largest_fitting_cubic(&self, bytes_per_cell: u64) -> u64 {
        integer_cbrt(self.max_fitting_cells(bytes_per_cell))
    }

    /// Checks whether a 3D lattice of `nx * ny * nz` cells at `bytes_per_cell` fits
    /// within the remaining budget, and computes storage-buffer chunking.
    pub fn check_lattice(
        &self,
        nx: u64,
        ny: u64,
        nz: u64,
        bytes_per_cell: u64,
    ) -> Result<AllocationPlan, GovernorError> {
        if nx == 0 || ny == 0 || nz == 0 || bytes_per_cell == 0 {
            return Err(GovernorError::InvalidDimensions);
        }
        let total_cells = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .unwrap_or(u64::MAX);
        let requested_bytes = total_cells.saturating_mul(bytes_per_cell);
        let limit_bytes = self.limit_bytes();
        let requested_mb = requested_bytes as f64 / (1024.0 * 1024.0);
        let limit_mb = limit_bytes as f64 / (1024.0 * 1024.0);

        if requested_bytes > limit_bytes {
            let max_fitting_cells = self.max_fitting_cells(bytes_per_cell);
            let suggested_cubic_dim = self.largest_fitting_cubic(bytes_per_cell);
            return Err(GovernorError::VramExceeded {
                tier: self.tier,
                requested_mb,
                limit_mb,
                shortfall_mb: requested_mb - limit_mb,
                max_fitting_cells,
                suggested_cubic_dim,
            });
        }

        let binding_cap = self.max_storage_binding_bytes.max(1024 * 1024);
        let num_chunks = requested_bytes.div_ceil(binding_cap).max(1);
        let chunk_bytes = requested_bytes.div_ceil(num_chunks);

        Ok(AllocationPlan {
            tier: self.tier,
            total_cells,
            bytes_per_cell,
            requested_bytes,
            requested_mb,
            hard_limit_mb: self.hard_limit_mb,
            headroom_mb: limit_mb - requested_mb,
            num_chunks,
            chunk_bytes,
        })
    }

    pub fn track_allocation(&mut self, bytes: u64) {
        self.allocated_bytes = self.allocated_bytes.saturating_add(bytes);
    }

    pub fn release_allocation(&mut self, bytes: u64) {
        self.allocated_bytes = self.allocated_bytes.saturating_sub(bytes);
    }
}

/// Exact floor cube root for `u64` (float seed, then integer correction).
fn integer_cbrt(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut r = (n as f64).cbrt() as u64;
    let cube = |v: u64| -> u128 { (v as u128) * (v as u128) * (v as u128) };
    while cube(r + 1) <= n as u128 {
        r += 1;
    }
    while cube(r) > n as u128 {
        r -= 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governor_refuses_512_cubed_fp16_lbm() {
        let gov = VramBudget::default();
        let err = gov.check_lattice(512, 512, 512, 55).unwrap_err();
        match err {
            GovernorError::VramExceeded {
                suggested_cubic_dim,
                ..
            } => {
                assert!((440..=465).contains(&suggested_cubic_dim));
            }
            _ => panic!("expected VramExceeded"),
        }
    }

    #[test]
    fn governor_allows_30m_cells_fp16_lbm() {
        let gov = VramBudget::default();
        let plan = gov.check_lattice(400, 300, 250, 55).unwrap();
        assert_eq!(plan.total_cells, 30_000_000);
        assert!(plan.requested_mb < 5_000.0);
        assert!(plan.num_chunks >= 1);
    }

    #[test]
    fn largest_fitting_cubic_is_exact() {
        let gov = VramBudget::default();
        for bpc in [55_u64, 96, 93, 172] {
            let d = gov.largest_fitting_cubic(bpc);
            let cells = gov.max_fitting_cells(bpc);
            let cube = |v: u64| -> u128 { (v as u128) * (v as u128) * (v as u128) };
            assert!(cube(d) <= cells as u128, "bpc={bpc} d={d} too large");
            assert!(cube(d + 1) > cells as u128, "bpc={bpc} d={d} too small");
            assert!(gov.check_lattice(d, d, d, bpc).is_ok(), "bpc={bpc} d={d} must fit");
            let err = gov.check_lattice(d + 1, d + 1, d + 1, bpc).unwrap_err();
            assert!(matches!(err, GovernorError::VramExceeded { suggested_cubic_dim, .. } if suggested_cubic_dim == d));
        }
        assert_eq!(gov.max_fitting_cells(0), 0);
        assert_eq!(gov.largest_fitting_cubic(0), 0);
    }

    #[test]
    fn tracked_allocation_shrinks_largest_fit() {
        let mut gov = VramBudget::default();
        let before = gov.largest_fitting_cubic(55);
        gov.track_allocation(4_000 * 1024 * 1024);
        let after = gov.largest_fitting_cubic(55);
        assert!(after < before);
        gov.release_allocation(4_000 * 1024 * 1024);
        assert_eq!(gov.largest_fitting_cubic(55), before);
    }

    /// A budget is a fraction of the memory that exists, at every size. The old
    /// floors made a small machine's budget larger than its RAM and made the
    /// integrated GPU's hard limit larger than the pool it is drawn from.
    #[test]
    fn budgets_never_exceed_the_memory_they_are_drawn_from() {
        for ram in [0_u64, 64, 256, 1_024, 2_048, 4_096, 8_192, 16_384, 65_536] {
            let cpu = VramBudget::for_cpu_fallback(ram);
            assert!(
                cpu.usable_vram_mb <= ram / 4,
                "cpu budget {} MB exceeds a quarter of {ram} MB",
                cpu.usable_vram_mb
            );
            assert_eq!(cpu.usable_vram_mb, cpu.hard_limit_mb);
            assert!(cpu.usable_vram_mb <= 4_096);

            let igpu = VramBudget::for_integrated_gpu(ram, 128 * 1024 * 1024);
            assert!(
                igpu.usable_vram_mb <= ram / 4,
                "igpu pool {} MB exceeds a quarter of {ram} MB",
                igpu.usable_vram_mb
            );
            assert!(
                igpu.hard_limit_mb <= igpu.usable_vram_mb,
                "igpu hard limit {} MB exceeds its own pool {} MB at {ram} MB RAM",
                igpu.hard_limit_mb,
                igpu.usable_vram_mb
            );
        }
        // The measured reference machine is unchanged: 16 GB RAM still budgets
        // 4 GB usable and 2 GB per run.
        let reference = VramBudget::for_integrated_gpu(16_384, 128 * 1024 * 1024);
        assert_eq!(reference.usable_vram_mb, 4_096);
        assert_eq!(reference.hard_limit_mb, 2_048);
        assert_eq!(VramBudget::for_cpu_fallback(16_384).usable_vram_mb, 4_096);
        // With nothing measured there is nothing to spend.
        assert_eq!(VramBudget::for_cpu_fallback(0).hard_limit_mb, 0);
    }

    #[test]
    fn governor_refuses_384_cubed_on_16gb_igpu() {
        let gov = VramBudget::for_integrated_gpu(16_384, 128 * 1024 * 1024);
        assert_eq!(gov.hard_limit_mb, 2_048);
        let err = gov.check_lattice(384, 384, 384, 55).unwrap_err();
        assert!(matches!(err, GovernorError::VramExceeded { tier: HardwareTier::IntegratedGpu, .. }));
    }
}
