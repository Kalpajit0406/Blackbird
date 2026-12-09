//! VRAM Budget Governor for the Dell RTX 3050 6 GB Laptop GPU.
//! Usable VRAM is 5,233 MB; hard solver budget is 5,000 MB.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DEFAULT_USABLE_VRAM_MB: u64 = 5_233;
pub const DEFAULT_HARD_LIMIT_MB: u64 = 5_000;

#[derive(Debug, Error, Serialize, Deserialize)]
pub enum GovernorError {
    #[error(
        "VRAM budget exceeded: requested {requested_mb:.1} MB > hard limit {limit_mb:.1} MB \
         (shortfall {shortfall_mb:.1} MB). Max fitting cells: {max_fitting_cells} \
         (suggested uniform cubic grid: {suggested_cubic_dim}^3)"
    )]
    VramExceeded {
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
    pub usable_vram_mb: u64,
    pub hard_limit_mb: u64,
}

impl Default for VramBudget {
    fn default() -> Self {
        Self {
            usable_vram_mb: DEFAULT_USABLE_VRAM_MB,
            hard_limit_mb: DEFAULT_HARD_LIMIT_MB,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllocationPlan {
    pub total_cells: u64,
    pub bytes_per_cell: u64,
    pub requested_bytes: u64,
    pub requested_mb: f64,
    pub hard_limit_mb: u64,
    pub headroom_mb: f64,
}

impl VramBudget {
    /// Checks whether a 3D lattice of `nx * ny * nz` cells at `bytes_per_cell` fits
    /// within the hard VRAM ceiling. Refuses oversize cases with a clear diagnostic.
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
        let limit_bytes = self.hard_limit_mb * 1024 * 1024;
        let requested_mb = requested_bytes as f64 / (1024.0 * 1024.0);
        let limit_mb = self.hard_limit_mb as f64;

        if requested_bytes > limit_bytes {
            let max_fitting_cells = limit_bytes / bytes_per_cell;
            let suggested_cubic_dim = (max_fitting_cells as f64).cbrt().floor() as u64;
            return Err(GovernorError::VramExceeded {
                requested_mb,
                limit_mb,
                shortfall_mb: requested_mb - limit_mb,
                max_fitting_cells,
                suggested_cubic_dim,
            });
        }

        Ok(AllocationPlan {
            total_cells,
            bytes_per_cell,
            requested_bytes,
            requested_mb,
            hard_limit_mb: self.hard_limit_mb,
            headroom_mb: limit_mb - requested_mb,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governor_refuses_512_cubed_fp16_lbm() {
        let gov = VramBudget::default();
        // 512^3 = 134,217,728 cells at 55 B/cell (FP16 storage Esoteric-Pull)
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
    }
}
