//! Shared lattice-Boltzmann validity bounds.
//!
//! The D3Q19 BGK collision is a second-order expansion about `rho = 1`,
//! `u = 0`. Outside the bounds below the expansion, not the solver, is what
//! answers. They live in `core` because both the CPU solver
//! (`blackbird-solvers::lbm`) and the GPU steppers (`blackbird-gpu`) must use
//! the same numbers: a stepper that refused at `1e-2` while its GPU twin
//! divided by `1e-4` would report two different verdicts for the same lattice.

/// Lowest fluid-cell density a lattice step can be read at.
///
/// `rho` is the sum of the 19 populations, and in exact arithmetic it is
/// conserved. A cell that has fallen this far has diverged. The old guard was
/// `rho.max(1e-6)`, which *amplified* the collapse: a `1e-20` cell was divided
/// by `1e-6` and produced a `1e14`-times velocity, turning a local collapse
/// into an immediate `NaN`. Below this floor the velocity is left at rest and
/// the step is reported, never silently rescaled.
pub const MIN_LATTICE_RHO: f64 = 1.0e-2;

/// Highest lattice speed the incompressible BGK collision is used at.
///
/// The equilibrium is a second-order expansion in `u/c_s`; at `u = 0.3` the
/// neglected terms are already a few percent, so a run that reaches this speed
/// is reported rather than trusted.
pub const MAX_LATTICE_SPEED: f64 = 0.3;
