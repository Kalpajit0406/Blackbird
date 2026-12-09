//! Design-only stubs for Phase 1 (VLM), Phase 2 (GPU LBM), and Phase 3 (RANS FVM).

/// Phase 1 (design-only): Horseshoe Vortex Lattice Method for full aircraft.
pub trait VortexLatticeSolver {
    fn tier_name(&self) -> &'static str {
        "Tier 1 VLM (Phase 1 - design-only)"
    }
}

/// Phase 2 (design-only): D3Q19 GPU LBM solver with Esoteric-Pull FP16 storage.
pub trait LatticeBoltzmannSolver {
    fn tier_name(&self) -> &'static str {
        "Tier 2 GPU LBM (Phase 2 - design-only)"
    }
}

/// Phase 3 (design-only): Unstructured cell-centred RANS FVM solver.
pub trait FiniteVolumeRansSolver {
    fn tier_name(&self) -> &'static str {
        "Tier 3 RANS FVM (Phase 3 - design-only)"
    }
}
