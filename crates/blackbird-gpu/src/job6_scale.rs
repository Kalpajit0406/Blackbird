//! Job 6 (scale): VRAM governor arithmetic and refusal proofs, clean-room.
//!
//! The budget itself lives in `blackbird-core::governor` (`VramBudget`):
//! discrete GPUs cap at 5,000 MB hard limit on the RTX 3050 6 GB class.
//! This module answers the same question on the budget that
//! `validate_lattice_budget` derives from the live GPU probe, so the
//! CLI report and the bench/case runners refuse over-limit lattices
//! with the same numbers. No GPU kernel runs here; refusal must happen
//! before any buffer is allocated.

use blackbird_core::{AllocationPlan, GovernorError, HardwareTier, VramBudget};

use crate::{GpuError, probe_gpu};

/// The budget `validate_lattice_budget` builds from the live probe.
pub fn live_budget() -> VramBudget {
    match probe_gpu() {
        Ok(rep) => budget_from_report(&rep),
        Err(_) => VramBudget::default(),
    }
}

/// Budget for an already-taken probe, so a caller that needs the adapter
/// facts too does not enumerate adapters twice (and cannot pair a live budget
/// with a different probe's adapter name).
pub fn budget_from_report(rep: &crate::GpuAdapterReport) -> VramBudget {
    match rep.chosen_tier {
        HardwareTier::DiscreteGpu => VramBudget::default(),
        HardwareTier::IntegratedGpu => {
            VramBudget::for_integrated_gpu(rep.os_pool_mb, rep.max_storage_buffer_binding_size_bytes)
        }
        HardwareTier::SoftwareFallback => {
            VramBudget::for_software_fallback(rep.max_storage_buffer_binding_size_bytes)
        }
        HardwareTier::CpuFallback => VramBudget::for_cpu_fallback(rep.os_pool_mb),
    }
}

/// Probe facts the CLI report needs alongside the arithmetic.
pub struct LiveBudgetInfo {
    pub adapter_name: String,
    pub tier: HardwareTier,
    pub supports_f16: bool,
    pub budget: VramBudget,
}

pub fn live_budget_info() -> LiveBudgetInfo {
    match probe_gpu() {
        Ok(rep) => LiveBudgetInfo {
            adapter_name: rep.name.clone(),
            tier: rep.chosen_tier,
            supports_f16: rep.supports_f16,
            budget: budget_from_report(&rep),
        },
        Err(_) => {
            let budget = VramBudget::default();
            LiveBudgetInfo {
                adapter_name: "none (default budget)".to_string(),
                tier: budget.tier,
                supports_f16: false,
                budget,
            }
        }
    }
}

/// Largest-fitting and refusal arithmetic for one bytes-per-cell value.
/// Pure budget math (no GPU needed), shared by the CLI and the tests.
pub fn scale_arithmetic(budget: &VramBudget, bytes_per_cell: u64) -> ScaleArithmetic {
    let max_cells = budget.max_fitting_cells(bytes_per_cell);
    let cubic = budget.largest_fitting_cubic(bytes_per_cell);
    let fits = budget.check_lattice(cubic, cubic, cubic, bytes_per_cell);
    let refuses_next = budget.check_lattice(cubic + 1, cubic + 1, cubic + 1, bytes_per_cell);
    ScaleArithmetic {
        bytes_per_cell,
        limit_bytes: budget.limit_bytes(),
        max_fitting_cells: max_cells,
        largest_cubic: cubic,
        largest_cubic_cells: cubic.saturating_mul(cubic).saturating_mul(cubic),
        largest_cubic_plan: fits.ok(),
        next_cubic_refused: refuses_next.is_err(),
        next_cubic_error: match refuses_next {
            Err(GovernorError::VramExceeded { suggested_cubic_dim, .. }) => Some(suggested_cubic_dim),
            _ => None,
        },
    }
}

#[derive(Debug, Clone)]
pub struct ScaleArithmetic {
    pub bytes_per_cell: u64,
    pub limit_bytes: u64,
    pub max_fitting_cells: u64,
    pub largest_cubic: u64,
    pub largest_cubic_cells: u64,
    pub largest_cubic_plan: Option<AllocationPlan>,
    pub next_cubic_refused: bool,
    pub next_cubic_error: Option<u64>,
}

/// Check one lattice against the live-probe budget (same path as the
/// bench and case runners). Returns `Ok(plan)` or the governor error.
pub fn check_live_lattice(
    nx: u64,
    ny: u64,
    nz: u64,
    bytes_per_cell: u64,
) -> Result<AllocationPlan, GpuError> {
    Ok(live_budget().check_lattice(nx, ny, nz, bytes_per_cell)?)
}

/// Refusal gate: the 512^3 probe lattice at `bytes_per_cell` must be
/// refused by the live budget and the error must name the largest
/// fitting cubic dim. Returns `(refused, suggested_cubic_dim, msg)`.
pub fn refusal_probe_512(bytes_per_cell: u64) -> (bool, Option<u64>, String) {
    match live_budget().check_lattice(512, 512, 512, bytes_per_cell) {
        Err(e @ GovernorError::VramExceeded { suggested_cubic_dim, .. }) => {
            (true, Some(suggested_cubic_dim), e.to_string())
        }
        Err(e) => (false, None, e.to_string()),
        Ok(plan) => (false, None, format!("accepted {} MB (unexpected)", plan.requested_mb)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discrete_largest_fit_fp16_and_fp32() {
        let gov = VramBudget::default();
        for bpc in [55_u64, 96] {
            let a = scale_arithmetic(&gov, bpc);
            assert!(a.largest_cubic_plan.is_some(), "bpc={bpc}");
            assert!(a.next_cubic_refused, "bpc={bpc} next cubic must refuse");
            assert_eq!(a.next_cubic_error, Some(a.largest_cubic));
            assert!(a.largest_cubic_cells <= a.max_fitting_cells);
        }
    }

    #[test]
    fn refusal_512_fp16_suggests_largest_cubic() {
        let (refused, suggested, _msg) = refusal_probe_512(55);
        // Live budget may be an iGPU/software budget on other machines;
        // the suggested dim must still match that budget's arithmetic.
        let live_expect = live_budget().largest_fitting_cubic(55);
        assert!(refused);
        assert_eq!(suggested, Some(live_expect));
    }

    /// The report and the arithmetic must come from the same probe: a budget
    /// built for one adapter and labelled with another is a silent lie.
    #[test]
    fn budget_from_report_matches_live_budget() {
        let info = live_budget_info();
        if info.adapter_name.starts_with("none") {
            assert!(matches!(info.tier, HardwareTier::DiscreteGpu));
        }
        assert_eq!(info.budget.tier, info.tier);
        assert_eq!(info.budget.limit_bytes(), live_budget().limit_bytes());
    }
}
