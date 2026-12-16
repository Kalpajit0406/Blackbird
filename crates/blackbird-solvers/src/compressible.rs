//! Workstream A: compressible-flow CFD (A1/A2 of `v2.md`), first slice.
//!
//! This module is a **1D conservative Euler solver** plus its exact-solution
//! oracles. It is deliberately a separate capability from the
//! incompressible `panel_2d`/VLM/RANS solvers: it conserves mass, momentum
//! and total energy, and it captures shocks.
//!
//! Formulation (calorically perfect gas, laminar/mean flow):
//!
//! - Conserved variables `U = [rho, rho*u, E]` with `E = rho*(e + u^2/2)`
//!   and `p = (gamma - 1) * (E - rho*u^2/2)`.
//! - Finite volume on a uniform 1D grid, HLLC flux (Toro 1994/2009,
//!   *Riemann Solvers and Numerical Methods for Fluid Dynamics*, ch. 10),
//!   MUSCL reconstruction with the minmod limiter (ch. 13), SSP-RK2
//!   (Heun) time integration (Shu & Osher 1988).
//! - Quasi-1D area variation through the standard source term
//!   `S = [0, p dA/dx, 0]` (Toro ch. 16).
//! - Positivity is preserved by **retrying with a smaller time step and
//!   first-order reconstruction** - never by clamping a density or a
//!   pressure. A state that still cannot be advanced is refused by name.
//!
//! Regime limits, stated on purpose: calorically perfect gas only, no
//! chemistry or real-gas thermo, 1D/quasi-1D only in this slice, and no
//! viscous terms yet (a separate slice, see `v2.md` A2 step 5). The
//! validated gates are the ones in `#[cfg(test)]` below: Sod shock tube
//! versus the exact Riemann solution under refinement, Rankine-Hugoniot
//! normal-shock jumps, a quasi-1D isentropic nozzle, and boundary
//! reflection/mass-energy balance tests.

use serde::Serialize;
use thiserror::Error;

/// Ratio of specific heats for air at moderate temperature.
pub const GAMMA_AIR: f64 = 1.4;
/// Specific gas constant for dry air [J/(kg K)].
pub const R_AIR_J_PER_KG_K: f64 = 287.05;
/// Default Courant number for the explicit solver.
pub const DEFAULT_CFL: f64 = 0.4;
/// Reconstruction-positivity retries per attempted step (each halves dt
/// and switches to first order).
pub const MAX_POSITIVITY_RETRIES: usize = 12;

/// A compressible-flow input or state the solver will not use.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum CompressibleError {
    #[error(
        "calorically perfect gas needs gamma in (1, 2] and a positive R, got gamma={gamma}, \
         r_gas={r_gas}"
    )]
    BadGas { gamma: f64, r_gas: f64 },
    #[error("Euler grid needs at least 2 cells and a positive finite length, got cells={cells}, length_m={length_m}")]
    BadGrid { cells: usize, length_m: f64 },
    #[error("initial state has {got} cells, the grid has {want}")]
    InitialLength { got: usize, want: usize },
    #[error("state at x={x_m} m has non-finite {field}={value}")]
    NonFinite {
        x_m: f64,
        field: &'static str,
        value: f64,
    },
    #[error("state at x={x_m} m has {field}={value}; a density and a pressure must be positive")]
    NonPositiveState {
        x_m: f64,
        field: &'static str,
        value: f64,
    },
    #[error("quasi-1D area at {x_m} m is {area_m2} m^2; every area must be positive and finite")]
    BadArea { x_m: f64, area_m2: f64 },
    #[error("CFL must be in (0, 1], got {0}")]
    BadCfl(f64),
    #[error("periodic boundaries must be set on both sides (left={left}, right={right})")]
    PeriodicMismatch { left: bool, right: bool },
    #[error("the step budget of {0} steps was exhausted before t_end")]
    StepBudgetExceeded(usize),
    #[error("time budget must be finite and positive, got {0} s")]
    BadTimeBudget(f64),
    #[error("step budget must be >= 1")]
    BadStepBudget,

    #[error("the HLLC wave-speed denominator is zero for states {left:?} / {right:?} (vacuum)")]
    VacuumWaveSpeeds {
        left: Primitive,
        right: Primitive,
    },
    #[error("the Roe-averaged enthalpy gives a negative sound speed squared ({0})")]
    NonPhysicalRoeAverage(f64),
    #[error("the exact Riemann solver did not converge on p* in {iterations} iterations")]
    RiemannNoConvergence { iterations: usize },
    #[error("exact Riemann sampling needs t > 0, got {0} s")]
    BadRiemannTime(f64),
    #[error("a positivity retry still left x={x_m} m with {field}={value} at step {step}")]
    PositivityRefused {
        step: usize,
        x_m: f64,
        field: &'static str,
        value: f64,
    },
}

/// A primitive-flow state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Primitive {
    /// Density [kg/m^3].
    pub rho_kg_m3: f64,
    /// Velocity in +x [m/s].
    pub u_m_s: f64,
    /// Static pressure [Pa].
    pub p_pa: f64,
}

impl Primitive {
    /// Builds and validates a primitive state.
    pub fn new(rho_kg_m3: f64, u_m_s: f64, p_pa: f64) -> Result<Self, CompressibleError> {
        let s = Self {
            rho_kg_m3,
            u_m_s,
            p_pa,
        };
        s.validate_at(0.0)?;
        Ok(s)
    }

    /// Refuses a non-finite or non-positive density/pressure.
    pub fn validate_at(&self, x_m: f64) -> Result<(), CompressibleError> {
        for (field, value) in [
            ("rho_kg_m3", self.rho_kg_m3),
            ("u_m_s", self.u_m_s),
            ("p_pa", self.p_pa),
        ] {
            if !value.is_finite() {
                return Err(CompressibleError::NonFinite { x_m, field, value });
            }
        }
        for (field, value) in [("rho_kg_m3", self.rho_kg_m3), ("p_pa", self.p_pa)] {
            if value <= 0.0 {
                return Err(CompressibleError::NonPositiveState { x_m, field, value });
            }
        }
        Ok(())
    }

    /// Speed of sound at this state [m/s].
    pub fn sound_speed(&self, gas: &IdealGas) -> Result<f64, CompressibleError> {
        self.validate_at(0.0)?;
        Ok((gas.gamma * self.p_pa / self.rho_kg_m3).sqrt())
    }

    /// Mach number at this state.
    pub fn mach(&self, gas: &IdealGas) -> Result<f64, CompressibleError> {
        let a = self.sound_speed(gas)?;
        Ok(self.u_m_s.abs() / a)
    }
}

/// Conserved variables `[rho, rho*u, E]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Conserved {
    /// Density [kg/m^3].
    pub rho_kg_m3: f64,
    /// Momentum per volume [kg/(m^2 s)].
    pub rho_u: f64,
    /// Total energy per volume [J/m^3].
    pub e_j_m3: f64,
}

impl Conserved {
    /// Conservative state with the given density, velocity and pressure.
    pub fn from_primitive(gas: &IdealGas, w: &Primitive) -> Result<Self, CompressibleError> {
        w.validate_at(0.0)?;
        Ok(Self {
            rho_kg_m3: w.rho_kg_m3,
            rho_u: w.rho_kg_m3 * w.u_m_s,
            e_j_m3: w.p_pa / (gas.gamma - 1.0) + 0.5 * w.rho_kg_m3 * w.u_m_s * w.u_m_s,
        })
    }

    /// Primitive state back out, refusing a non-positive density/pressure.
    pub fn to_primitive(&self, gas: &IdealGas, x_m: f64) -> Result<Primitive, CompressibleError> {
        for (field, value) in [
            ("rho_kg_m3", self.rho_kg_m3),
            ("rho_u", self.rho_u),
            ("e_j_m3", self.e_j_m3),
        ] {
            if !value.is_finite() {
                return Err(CompressibleError::NonFinite { x_m, field, value });
            }
        }
        if self.rho_kg_m3 <= 0.0 {
            return Err(CompressibleError::NonPositiveState {
                x_m,
                field: "rho_kg_m3",
                value: self.rho_kg_m3,
            });
        }
        let u = self.rho_u / self.rho_kg_m3;
        let p = (gas.gamma - 1.0) * (self.e_j_m3 - 0.5 * self.rho_u * u);
        if p <= 0.0 {
            return Err(CompressibleError::NonPositiveState {
                x_m,
                field: "p_pa",
                value: p,
            });
        }
        let w = Primitive {
            rho_kg_m3: self.rho_kg_m3,
            u_m_s: u,
            p_pa: p,
        };
        w.validate_at(x_m)?;
        Ok(w)
    }

    fn add_scaled(&mut self, rhs: &[f64; 3], scale: f64) {
        self.rho_kg_m3 += scale * rhs[0];
        self.rho_u += scale * rhs[1];
        self.e_j_m3 += scale * rhs[2];
    }
}

/// A calorically perfect gas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdealGas {
    /// Ratio of specific heats.
    pub gamma: f64,
    /// Specific gas constant [J/(kg K)].
    pub r_gas: f64,
}

impl IdealGas {
    /// Air at moderate temperature: `gamma = 1.4`, `R = 287.05`.
    pub const fn air() -> Self {
        Self {
            gamma: GAMMA_AIR,
            r_gas: R_AIR_J_PER_KG_K,
        }
    }

    /// Validates and builds a gas model.
    pub fn new(gamma: f64, r_gas: f64) -> Result<Self, CompressibleError> {
        if !gamma.is_finite() || gamma <= 1.0 || gamma > 2.0 || !r_gas.is_finite() || r_gas <= 0.0
        {
            return Err(CompressibleError::BadGas { gamma, r_gas });
        }
        Ok(Self { gamma, r_gas })
    }

    /// `C_p` [J/(kg K)].
    pub fn cp(&self) -> f64 {
        self.gamma * self.r_gas / (self.gamma - 1.0)
    }

    /// `C_v` [J/(kg K)].
    pub fn cv(&self) -> f64 {
        self.r_gas / (self.gamma - 1.0)
    }

    /// Specific total enthalpy of a primitive state [J/kg].
    pub fn total_enthalpy(&self, w: &Primitive) -> Result<f64, CompressibleError> {
        w.validate_at(0.0)?;
        Ok(self.gamma * w.p_pa / ((self.gamma - 1.0) * w.rho_kg_m3) + 0.5 * w.u_m_s * w.u_m_s)
    }

    /// Static temperature from density and pressure [K].
    pub fn temperature(&self, w: &Primitive) -> Result<f64, CompressibleError> {
        w.validate_at(0.0)?;
        Ok(w.p_pa / (self.r_gas * w.rho_kg_m3))
    }
}

/// Physical Euler flux `[rho*u, rho*u^2 + p, u*(E + p)]`.
pub fn euler_flux(gas: &IdealGas, w: &Primitive) -> Result<[f64; 3], CompressibleError> {
    let u = Conserved::from_primitive(gas, w)?;
    Ok([
        w.rho_kg_m3 * w.u_m_s,
        w.rho_kg_m3 * w.u_m_s * w.u_m_s + w.p_pa,
        w.u_m_s * (u.e_j_m3 + w.p_pa),
    ])
}

/// HLLC flux for the 1D Euler equations (Toro 2009, ch. 10).
pub fn hllc_flux(
    gas: &IdealGas,
    left: &Primitive,
    right: &Primitive,
) -> Result<[f64; 3], CompressibleError> {
    left.validate_at(0.0)?;
    right.validate_at(0.0)?;
    let fl = euler_flux(gas, left)?;
    let fr = euler_flux(gas, right)?;
    let ul = Conserved::from_primitive(gas, left)?;
    let ur = Conserved::from_primitive(gas, right)?;
    let a_l = (gas.gamma * left.p_pa / left.rho_kg_m3).sqrt();
    let a_r = (gas.gamma * right.p_pa / right.rho_kg_m3).sqrt();
    let sl = left.rho_kg_m3.sqrt();
    let sr = right.rho_kg_m3.sqrt();
    let sum = sl + sr;
    let u_roe = (sl * left.u_m_s + sr * right.u_m_s) / sum;
    let h_l = (ul.e_j_m3 + left.p_pa) / left.rho_kg_m3;
    let h_r = (ur.e_j_m3 + right.p_pa) / right.rho_kg_m3;
    let h_roe = (sl * h_l + sr * h_r) / sum;
    let a_roe_sq = (gas.gamma - 1.0) * (h_roe - 0.5 * u_roe * u_roe);
    if a_roe_sq < 0.0 || !a_roe_sq.is_finite() {
        return Err(CompressibleError::NonPhysicalRoeAverage(a_roe_sq));
    }
    let a_roe = a_roe_sq.sqrt();
    let s_l = (left.u_m_s - a_l).min(u_roe - a_roe);
    let s_r = (right.u_m_s + a_r).max(u_roe + a_roe);

    if s_l >= 0.0 {
        return Ok(fl);
    }
    if s_r <= 0.0 {
        return Ok(fr);
    }
    let denom = left.rho_kg_m3 * (s_l - left.u_m_s) - right.rho_kg_m3 * (s_r - right.u_m_s);
    if denom.abs() < f64::EPSILON {
        return Err(CompressibleError::VacuumWaveSpeeds {
            left: *left,
            right: *right,
        });
    }
    let s_m = (right.p_pa - left.p_pa
        + left.rho_kg_m3 * left.u_m_s * (s_l - left.u_m_s)
        - right.rho_kg_m3 * right.u_m_s * (s_r - right.u_m_s))
        / denom;

    let star = |side: &Primitive, u_side: &Conserved, s_side: f64| -> [f64; 3] {
        let factor = side.rho_kg_m3 * (s_side - side.u_m_s) / (s_side - s_m);
        let e_star = u_side.e_j_m3 / side.rho_kg_m3
            + (s_m - side.u_m_s)
                * (s_m + side.p_pa / (side.rho_kg_m3 * (s_side - side.u_m_s)));
        [factor, factor * s_m, factor * e_star]
    };
    if s_m >= 0.0 {
        let us = star(left, &ul, s_l);
        Ok([
            fl[0] + s_l * (us[0] - ul.rho_kg_m3),
            fl[1] + s_l * (us[1] - ul.rho_u),
            fl[2] + s_l * (us[2] - ul.e_j_m3),
        ])
    } else {
        let us = star(right, &ur, s_r);
        Ok([
            fr[0] + s_r * (us[0] - ur.rho_kg_m3),
            fr[1] + s_r * (us[1] - ur.rho_u),
            fr[2] + s_r * (us[2] - ur.e_j_m3),
        ])
    }
}

/// One boundary condition for the 1D solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Boundary1d {
    /// Zero-gradient (all primitive variables extrapolated). The cheap
    /// non-reflecting outflow used for supersonic/subsonic exits.
    Transmissive,
    /// Solid slip wall: the ghost velocity is mirrored, so mass flux is zero.
    ReflectiveWall,
    /// Fixed ghost state (a held reservoir or a prescribed inflow).
    FixedState(Primitive),
    /// Subsonic pressure outlet: static pressure held at `pressure_pa`,
    /// density isentropically adjusted, velocity extrapolated. Fixed
    /// pressure means an acoustic wave reaching it reflects.
    SubsonicOutlet { pressure_pa: f64 },
    /// Characteristic non-reflecting subsonic outflow at `back_pressure_pa`:
    /// the incoming Riemann invariant comes from a reservoir at rest with
    /// the back pressure and the interior entropy, the outgoing one from
    /// the interior. Valid while the flow at the boundary is subsonic
    /// (|u| < a); supersonic outflow extrapolates.
    CharacteristicOutlet { back_pressure_pa: f64 },
    /// Periodic pair; both boundaries must be periodic and the wrap face
    /// flux is shared, so mass and energy are conserved exactly.
    Periodic,
}

/// Quasi-1D area data: a cell area per cell and a face area per face
/// (`cells + 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct Quasi1dArea {
    /// Cell-centre area [m^2], one per cell.
    pub cell_area_m2: Vec<f64>,
    /// Face area [m^2], `cells + 1` entries.
    pub face_area_m2: Vec<f64>,
}

impl Quasi1dArea {
    /// Validates a cell/face area pair.
    pub fn new(
        cell_area_m2: Vec<f64>,
        face_area_m2: Vec<f64>,
        length_m: f64,
    ) -> Result<Self, CompressibleError> {
        if face_area_m2.len() != cell_area_m2.len() + 1 {
            return Err(CompressibleError::BadArea {
                x_m: length_m,
                area_m2: face_area_m2.len() as f64,
            });
        }
        for (i, a) in cell_area_m2.iter().enumerate() {
            if !a.is_finite() || *a <= 0.0 {
                return Err(CompressibleError::BadArea {
                    x_m: (i as f64 + 0.5) * length_m / cell_area_m2.len() as f64,
                    area_m2: *a,
                });
            }
        }
        for (j, a) in face_area_m2.iter().enumerate() {
            if !a.is_finite() || *a <= 0.0 {
                return Err(CompressibleError::BadArea {
                    x_m: j as f64 * length_m / cell_area_m2.len() as f64,
                    area_m2: *a,
                });
            }
        }
        Ok(Self {
            cell_area_m2,
            face_area_m2,
        })
    }

    /// Builds area data from an analytic `area(x)` over `[0, length]`.
    pub fn from_function(
        length_m: f64,
        cells: usize,
        area: impl Fn(f64) -> f64,
    ) -> Result<Self, CompressibleError> {
        if cells < 2 || !length_m.is_finite() || length_m <= 0.0 {
            return Err(CompressibleError::BadGrid { cells, length_m });
        }
        let dx = length_m / cells as f64;
        let cell = (0..cells)
            .map(|i| area((i as f64 + 0.5) * dx))
            .collect::<Vec<_>>();
        let face = (0..=cells).map(|j| area(j as f64 * dx)).collect::<Vec<_>>();
        Self::new(cell, face, length_m)
    }
}

/// Euler solver configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Euler1dConfig {
    /// Domain length [m].
    pub length_m: f64,
    /// Cell count.
    pub cells: usize,
    /// Courant number `(0, 1]`.
    pub cfl: f64,
    /// Simulation end time [s].
    pub t_end_s: f64,
    /// Hard step budget.
    pub max_steps: usize,
    /// MUSCL reconstruction on; off is first-order.
    pub limiter: bool,
}

impl Euler1dConfig {
    /// Validates the configuration.
    pub fn validate(&self) -> Result<(), CompressibleError> {
        if self.cells < 2 || !self.length_m.is_finite() || self.length_m <= 0.0 {
            return Err(CompressibleError::BadGrid {
                cells: self.cells,
                length_m: self.length_m,
            });
        }
        if !self.cfl.is_finite() || self.cfl <= 0.0 || self.cfl > 1.0 {
            return Err(CompressibleError::BadCfl(self.cfl));
        }
        if !self.t_end_s.is_finite() || self.t_end_s <= 0.0 {
            return Err(CompressibleError::BadTimeBudget(self.t_end_s));
        }
        if self.max_steps == 0 {
            return Err(CompressibleError::BadStepBudget);
        }
        Ok(())
    }
}

/// A finished 1D solution snapshot.
#[derive(Debug, Clone, Serialize)]
pub struct Euler1dSnapshot {
    /// Cell-centre x [m].
    pub x_m: Vec<f64>,
    /// Cell-centre primitive states.
    pub primitive: Vec<Primitive>,
    /// Simulated time [s].
    pub time_s: f64,
    /// Steps taken.
    pub steps: usize,
    /// Smallest time step used [s].
    pub min_dt_s: f64,
    /// Integrated mass [kg] (or [kg/m^2] without an area).
    pub mass: f64,
    /// Integrated total energy [J] (or [J/m^2]).
    pub total_energy_j: f64,
    /// Number of time-step halvings forced by positivity.
    pub positivity_retries: usize,
}

/// A 1D conservative Euler solver.
#[derive(Debug, Clone)]
pub struct Euler1dSolver {
    gas: IdealGas,
    config: Euler1dConfig,
    dx: f64,
    area: Option<Quasi1dArea>,
    cell: Vec<Conserved>,
    bc_left: Boundary1d,
    bc_right: Boundary1d,
    time_s: f64,
    steps: usize,
    min_dt_s: f64,
    positivity_retries: usize,
}

impl Euler1dSolver {
    /// Builds a solver from an initial cell state.
    pub fn new(
        gas: IdealGas,
        config: Euler1dConfig,
        initial: &[Primitive],
        bc_left: Boundary1d,
        bc_right: Boundary1d,
        area: Option<Quasi1dArea>,
    ) -> Result<Self, CompressibleError> {
        config.validate()?;
        if initial.len() != config.cells {
            return Err(CompressibleError::InitialLength {
                got: initial.len(),
                want: config.cells,
            });
        }
        if matches!(bc_left, Boundary1d::Periodic) != matches!(bc_right, Boundary1d::Periodic) {
            return Err(CompressibleError::PeriodicMismatch {
                left: matches!(bc_left, Boundary1d::Periodic),
                right: matches!(bc_right, Boundary1d::Periodic),
            });
        }
        if let Some(a) = &area {
            if a.cell_area_m2.len() != config.cells
                || a.face_area_m2.len() != config.cells + 1
            {
                return Err(CompressibleError::BadArea {
                    x_m: config.length_m,
                    area_m2: a.cell_area_m2.len() as f64,
                });
            }
        }
        let dx = config.length_m / config.cells as f64;
        let mut cell = Vec::with_capacity(config.cells);
        for (i, w) in initial.iter().enumerate() {
            let x = (i as f64 + 0.5) * dx;
            w.validate_at(x)?;
            cell.push(Conserved::from_primitive(&gas, w)?);
        }
        Ok(Self {
            gas,
            config,
            dx,
            area,
            cell,
            bc_left,
            bc_right,
            time_s: 0.0,
            steps: 0,
            min_dt_s: f64::INFINITY,
            positivity_retries: 0,
        })
    }

    fn x_center(&self, i: usize) -> f64 {
        (i as f64 + 0.5) * self.dx
    }

    fn cell_area(&self, i: usize) -> f64 {
        self.area
            .as_ref()
            .map_or(1.0, |a| a.cell_area_m2[i])
    }

    fn face_area(&self, j: usize) -> f64 {
        self.area.as_ref().map_or(1.0, |a| a.face_area_m2[j])
    }

    /// Current primitive states.
    pub fn primitive(&self) -> Result<Vec<Primitive>, CompressibleError> {
        self.cell
            .iter()
            .enumerate()
            .map(|(i, u)| u.to_primitive(&self.gas, self.x_center(i)))
            .collect()
    }

    /// Current simulated time [s].
    pub fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Steps taken.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Integrated mass.
    pub fn mass(&self) -> f64 {
        self.cell
            .iter()
            .enumerate()
            .map(|(i, u)| u.rho_kg_m3 * self.cell_area(i) * self.dx)
            .sum()
    }

    /// Integrated total energy.
    pub fn total_energy(&self) -> f64 {
        self.cell
            .iter()
            .enumerate()
            .map(|(i, u)| u.e_j_m3 * self.cell_area(i) * self.dx)
            .sum()
    }

    /// Stable time step from the acoustic CFL condition.
    pub fn stable_dt(&self) -> Result<f64, CompressibleError> {
        let mut max_rate: f64 = 0.0;
        for (i, u) in self.cell.iter().enumerate() {
            let w = u.to_primitive(&self.gas, self.x_center(i))?;
            let a = w.sound_speed(&self.gas)?;
            max_rate = max_rate.max((w.u_m_s.abs() + a) / self.dx);
        }
        if max_rate <= 0.0 || !max_rate.is_finite() {
            return Err(CompressibleError::NonPhysicalRoeAverage(max_rate));
        }
        Ok(self.config.cfl / max_rate)
    }

    fn minmod(a: f64, b: f64) -> f64 {
        if a * b <= 0.0 {
            0.0
        } else if a.abs() < b.abs() {
            a
        } else {
            b
        }
    }

    /// MUSCL states at the interface between cell `i` and cell `i + 1`.
    fn reconstruct(&self, w: &[Primitive], i: usize) -> (Primitive, Primitive) {
        let slope = |a: f64, b: f64, c: f64| Self::minmod(b - a, c - b);
        let left = if i == 0 {
            w[0]
        } else {
            let s = |k: fn(&Primitive) -> f64| slope(k(&w[i - 1]), k(&w[i]), k(&w[i + 1]));
            Primitive {
                rho_kg_m3: w[i].rho_kg_m3 + 0.5 * s(|p| p.rho_kg_m3),
                u_m_s: w[i].u_m_s + 0.5 * s(|p| p.u_m_s),
                p_pa: w[i].p_pa + 0.5 * s(|p| p.p_pa),
            }
        };
        let right = if i + 2 >= w.len() {
            w[i + 1]
        } else {
            let s = |k: fn(&Primitive) -> f64| slope(k(&w[i]), k(&w[i + 1]), k(&w[i + 2]));
            Primitive {
                rho_kg_m3: w[i + 1].rho_kg_m3 - 0.5 * s(|p| p.rho_kg_m3),
                u_m_s: w[i + 1].u_m_s - 0.5 * s(|p| p.u_m_s),
                p_pa: w[i + 1].p_pa - 0.5 * s(|p| p.p_pa),
            }
        };
        (left, right)
    }

    fn boundary_flux(
        &self,
        bc: Boundary1d,
        w_edge: &Primitive,
        left_side: bool,
    ) -> Result<[f64; 3], CompressibleError> {
        match bc {
            Boundary1d::Transmissive => euler_flux(&self.gas, w_edge),
            Boundary1d::ReflectiveWall => {
                let ghost = Primitive {
                    rho_kg_m3: w_edge.rho_kg_m3,
                    u_m_s: -w_edge.u_m_s,
                    p_pa: w_edge.p_pa,
                };
                if left_side {
                    hllc_flux(&self.gas, &ghost, w_edge)
                } else {
                    hllc_flux(&self.gas, w_edge, &ghost)
                }
            }
            Boundary1d::FixedState(state) => {
                if left_side {
                    hllc_flux(&self.gas, &state, w_edge)
                } else {
                    hllc_flux(&self.gas, w_edge, &state)
                }
            }
            Boundary1d::SubsonicOutlet { pressure_pa } => {
                // Static pressure held, density asked isentropically, velocity
                // extrapolated. This is the standard fixed-pressure outlet;
                // it is NOT an acoustic non-reflecting condition (a wave
                // reaching it reflects), which is why
                // [Boundary1d::CharacteristicOutlet] exists beside it.
                if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
                    return Err(CompressibleError::NonPositiveState {
                        x_m: 0.0,
                        field: "boundary pressure_pa",
                        value: pressure_pa,
                    });
                }
                let ghost = Primitive {
                    rho_kg_m3: w_edge.rho_kg_m3
                        * (pressure_pa / w_edge.p_pa).powf(1.0 / self.gas.gamma),
                    u_m_s: w_edge.u_m_s,
                    p_pa: pressure_pa,
                };
                if left_side {
                    hllc_flux(&self.gas, &ghost, w_edge)
                } else {
                    hllc_flux(&self.gas, w_edge, &ghost)
                }
            }
            Boundary1d::CharacteristicOutlet { back_pressure_pa } => {
                // Characteristic non-reflecting subsonic outflow: the one
                // incoming Riemann invariant comes from a reservoir at rest
                // with the stated back pressure and the interior entropy;
                // the outgoing invariant comes from the interior.
                if !back_pressure_pa.is_finite() || back_pressure_pa <= 0.0 {
                    return Err(CompressibleError::NonPositiveState {
                        x_m: 0.0,
                        field: "boundary back_pressure_pa",
                        value: back_pressure_pa,
                    });
                }
                let gamma = self.gas.gamma;
                let a_edge = (gamma * w_edge.p_pa / w_edge.rho_kg_m3).sqrt();
                if left_side {
                    if w_edge.u_m_s + a_edge <= 0.0 {
                        return euler_flux(&self.gas, w_edge);
                    }

                } else {
                    if w_edge.u_m_s - a_edge >= 0.0 {
                        return euler_flux(&self.gas, w_edge);
                    }

                }
                let entropy = w_edge.p_pa / w_edge.rho_kg_m3.powf(gamma);
                let rho_reservoir = (back_pressure_pa / entropy).powf(1.0 / gamma);
                let a_reservoir = (gamma * back_pressure_pa / rho_reservoir).sqrt();
                let km1 = gamma - 1.0;
                let (r_plus, r_minus) = if left_side {
                    (
                        2.0 * a_reservoir / km1,
                        w_edge.u_m_s - 2.0 * a_edge / km1,
                    )
                } else {
                    (
                        w_edge.u_m_s + 2.0 * a_edge / km1,
                        -2.0 * a_reservoir / km1,
                    )
                };
                let a_g = 0.25 * km1 * (r_plus - r_minus);
                if a_g <= 0.0 || !a_g.is_finite() {
                    return Err(CompressibleError::NonPositiveState {
                        x_m: 0.0,
                        field: "boundary sound speed",
                        value: a_g,
                    });
                }
                let u_g = 0.5 * (r_plus + r_minus);
                let rho_g = (a_g * a_g / (gamma * entropy)).powf(1.0 / km1);
                let ghost = Primitive {
                    rho_kg_m3: rho_g,
                    u_m_s: u_g,
                    p_pa: rho_g * a_g * a_g / gamma,
                };
                if left_side {
                    hllc_flux(&self.gas, &ghost, w_edge)
                } else {
                    hllc_flux(&self.gas, w_edge, &ghost)
                }
            }
            Boundary1d::Periodic => unreachable!("periodic faces are handled in the flux loop"),
        }
    }

    fn rhs(&self, states: &[Conserved], limiter: bool) -> Result<Vec<[f64; 3]>, CompressibleError> {
        let n = states.len();
        let mut w = Vec::with_capacity(n);
        for (i, u) in states.iter().enumerate() {
            w.push(u.to_primitive(&self.gas, self.x_center(i))?);
        }
        let mut flux = vec![[0.0_f64; 3]; n + 1];
        for (i, slot) in flux.iter_mut().enumerate().take(n).skip(1) {
            let (left, right) = if limiter {
                self.reconstruct(&w, i - 1)
            } else {
                (w[i - 1], w[i])
            };
            *slot = hllc_flux(&self.gas, &left, &right)?;
        }
        if matches!(self.bc_left, Boundary1d::Periodic) {
            // One shared wrap-face flux keeps mass and energy conserved
            // exactly; first order there, as the reconstructed stencil would
            // need cells from across the wrap.
            let interior = hllc_flux(&self.gas, &w[n - 1], &w[0])?;
            flux[0] = interior;
            flux[n] = interior;
        } else {
            flux[0] = self.boundary_flux(self.bc_left, &w[0], true)?;
            flux[n] = self.boundary_flux(self.bc_right, &w[n - 1], false)?;
        }

        let mut out = vec![[0.0_f64; 3]; n];
        for i in 0..n {
            let a_l = self.face_area(i);
            let a_r = self.face_area(i + 1);
            let volume = self.dx * self.cell_area(i);
            for (k, o) in out[i].iter_mut().enumerate() {
                *o = -(a_r * flux[i + 1][k] - a_l * flux[i][k]) / volume;
            }
            if self.area.is_some() {
                // Quasi-1D momentum source `p dA/dx` (Toro ch. 16).
                out[i][1] += w[i].p_pa * (a_r - a_l) / volume;
            }
        }
        Ok(out)
    }

    fn try_step(
        &self,
        states: &[Conserved],
        dt: f64,
        limiter: bool,
    ) -> Result<Vec<Conserved>, CompressibleError> {
        let k1 = self.rhs(states, limiter)?;
        let mut u1 = Vec::with_capacity(states.len());
        for (i, u) in states.iter().enumerate() {
            let mut nu = *u;
            nu.add_scaled(&k1[i], dt);
            u1.push(nu);
        }
        let k2 = self.rhs(&u1, limiter)?;
        let mut next = Vec::with_capacity(states.len());
        for (i, base) in states.iter().enumerate() {
            // Heun: U^{n+1} = U^n + dt/2 * (L(U^n) + L(U*)).
            let heun = Conserved {
                rho_kg_m3: 0.5 * (base.rho_kg_m3 + u1[i].rho_kg_m3 + dt * k2[i][0]),
                rho_u: 0.5 * (base.rho_u + u1[i].rho_u + dt * k2[i][1]),
                e_j_m3: 0.5 * (base.e_j_m3 + u1[i].e_j_m3 + dt * k2[i][2]),
            };
            heun_check(&heun, &self.gas, self.x_center(i))?;
            next.push(heun);
        }
        Ok(next)
    }

    /// Advances one adaptive step. Returns the step actually taken [s].
    pub fn step(&mut self) -> Result<f64, CompressibleError> {
        if self.steps >= self.config.max_steps {
            return Err(CompressibleError::StepBudgetExceeded(self.steps));
        }
        let mut dt = self.stable_dt()?;
        let remaining = self.config.t_end_s - self.time_s;
        if remaining <= 0.0 {
            return Ok(0.0);
        }
        dt = dt.min(remaining);
        let base = self.cell.clone();
        let mut limiter = self.config.limiter;
        for attempt in 0..=MAX_POSITIVITY_RETRIES {
            match self.try_step(&base, dt, limiter) {
                Ok(next) => {
                    self.cell = next;
                    self.time_s += dt;
                    self.steps += 1;
                    self.min_dt_s = self.min_dt_s.min(dt);
                    if attempt > 0 {
                        self.positivity_retries += attempt;
                    }
                    return Ok(dt);
                }
                Err(err) if is_positivity(&err) => {
                    if attempt == MAX_POSITIVITY_RETRIES {
                        let x_m = match &err {
                            CompressibleError::NonPositiveState { x_m, .. }
                            | CompressibleError::NonFinite { x_m, .. } => *x_m,
                            _ => 0.0,
                        };
                        return Err(CompressibleError::PositivityRefused {
                            step: self.steps,
                            x_m,
                            field: "state",
                            value: dt,
                        });
                    }
                    dt *= 0.5;
                    limiter = false;
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!("the retry loop returns on every path")
    }

    /// Advances to `t_end_s` (or the step budget), returning a snapshot.
    pub fn solve(&mut self) -> Result<Euler1dSnapshot, CompressibleError> {
        while self.time_s < self.config.t_end_s && self.steps < self.config.max_steps {
            if self.step()? <= 0.0 {
                break;
            }
        }
        self.snapshot()
    }

    /// Builds a snapshot of the current state.
    pub fn snapshot(&self) -> Result<Euler1dSnapshot, CompressibleError> {
        Ok(Euler1dSnapshot {
            x_m: (0..self.config.cells).map(|i| self.x_center(i)).collect(),
            primitive: self.primitive()?,
            time_s: self.time_s,
            steps: self.steps,
            min_dt_s: if self.min_dt_s.is_finite() {
                self.min_dt_s
            } else {
                0.0
            },
            mass: self.mass(),
            total_energy_j: self.total_energy(),
            positivity_retries: self.positivity_retries,
        })
    }
}

fn is_positivity(err: &CompressibleError) -> bool {
    matches!(
        err,
        CompressibleError::NonPositiveState { .. }
            | CompressibleError::NonFinite { .. }
            | CompressibleError::NonPhysicalRoeAverage(_)
            | CompressibleError::VacuumWaveSpeeds { .. }
    )
}

fn heun_check(u: &Conserved, gas: &IdealGas, x: f64) -> Result<(), CompressibleError> {
    u.to_primitive(gas, x).map(|_| ())
}

/// Runs a 1D Euler case to `config.t_end_s`.
#[allow(clippy::too_many_arguments)]
pub fn run_1d_euler(
    gas: IdealGas,
    config: Euler1dConfig,
    initial: &[Primitive],
    bc_left: Boundary1d,
    bc_right: Boundary1d,
    area: Option<Quasi1dArea>,
) -> Result<Euler1dSnapshot, CompressibleError> {
    let mut solver = Euler1dSolver::new(gas, config, initial, bc_left, bc_right, area)?;
    solver.solve()
}

// ---------------------------------------------------------------------------
// Exact Riemann solution for the 1D Euler equations (Toro 2009, ch. 4).
// Used as the validation oracle, and exposed because a shock-tube answer is
// useful outside tests.
// ---------------------------------------------------------------------------

/// Star-region state and wave character of a Riemann problem.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RiemannStar {
    /// Star pressure [Pa].
    pub p_star_pa: f64,
    /// Star velocity [m/s].
    pub u_star_m_s: f64,
    /// Left wave is a shock (otherwise a rarefaction).
    pub left_is_shock: bool,
    /// Right wave is a shock (otherwise a rarefaction).
    pub right_is_shock: bool,
    /// Left shock/head speed [m/s] (rarefaction head).
    pub left_wave_speed_m_s: f64,
    /// Right shock/tail speed [m/s] (rarefaction tail).
    pub right_wave_speed_m_s: f64,
}

fn riemann_f(gas: &IdealGas, side: &Primitive, p: f64) -> (f64, f64) {
    let a = (gas.gamma * side.p_pa / side.rho_kg_m3).sqrt();
    if p > side.p_pa {
        let ak = 2.0 / ((gas.gamma + 1.0) * side.rho_kg_m3);
        let bk = (gas.gamma - 1.0) / (gas.gamma + 1.0) * side.p_pa;
        let root = (ak / (p + bk)).sqrt();
        (
            (p - side.p_pa) * root,
            root * (1.0 - (p - side.p_pa) / (2.0 * (p + bk))),
        )
    } else {
        let ratio = p / side.p_pa;
        let expo = (gas.gamma - 1.0) / (2.0 * gas.gamma);
        (
            2.0 * a / (gas.gamma - 1.0) * (ratio.powf(expo) - 1.0),
            ratio.powf(-(gas.gamma + 1.0) / (2.0 * gas.gamma)) / (side.rho_kg_m3 * a),
        )
    }
}

/// Solves the exact Riemann problem for two uniform states.
pub fn exact_riemann_star(
    gas: &IdealGas,
    left: &Primitive,
    right: &Primitive,
) -> Result<RiemannStar, CompressibleError> {
    left.validate_at(0.0)?;
    right.validate_at(0.0)?;
    let f = |p: f64| {
        let (fl, _) = riemann_f(gas, left, p);
        let (fr, _) = riemann_f(gas, right, p);
        fl + fr + (right.u_m_s - left.u_m_s)
    };
    // Bracket p* then bisect: `f` is monotone increasing in p.
    let p_min = 1e-12 * left.p_pa.min(right.p_pa);
    let mut lo = p_min.ln();
    let mut hi = (10.0 * left.p_pa.max(right.p_pa)).ln();
    let mut f_hi = f(hi.exp());
    let mut guard = 0;
    while f_hi < 0.0 {
        hi += 1.0_f64.ln();
        f_hi = f(hi.exp());
        guard += 1;
        if guard > 200 {
            return Err(CompressibleError::RiemannNoConvergence { iterations: guard });
        }
    }
    let mut iterations = 0;
    // Newton from Toro's initial guess, falling back to bisection.
    let a_l = (gas.gamma * left.p_pa / left.rho_kg_m3).sqrt();
    let a_r = (gas.gamma * right.p_pa / right.rho_kg_m3).sqrt();
    let num = a_l + a_r - 0.5 * (gas.gamma - 1.0) * (right.u_m_s - left.u_m_s);
    let expo = 2.0 * gas.gamma / (gas.gamma - 1.0);
    let denominator = a_l / left.p_pa.powf((gas.gamma - 1.0) / (2.0 * gas.gamma))
        + a_r / right.p_pa.powf((gas.gamma - 1.0) / (2.0 * gas.gamma));
    let mut p = if denominator > 0.0 && num > 0.0 {
        (num / denominator).powf(expo)
    } else {
        (lo.exp() + hi.exp()) * 0.5
    };
    loop {
        iterations += 1;
        if iterations > 200 {
            return Err(CompressibleError::RiemannNoConvergence { iterations });
        }
        let (fl, dfl) = riemann_f(gas, left, p);
        let (fr, dfr) = riemann_f(gas, right, p);
        let value = fl + fr + (right.u_m_s - left.u_m_s);
        if value.abs() < 1e-12 * left.p_pa.max(right.p_pa) {
            break;
        }
        let derivative = dfl + dfr;
        let candidate = if derivative > 0.0 && derivative.is_finite() {
            p - value / derivative
        } else {
            f64::NAN
        };
        if candidate.is_finite() && candidate > 0.0 && candidate > lo.exp() && candidate < hi.exp() {
            p = candidate;
        } else {
            // Bisection fallback on the current bracket.
            if value > 0.0 {
                hi = p.ln();
            } else {
                lo = p.ln();
            }
            p = (lo.exp() + hi.exp()) * 0.5;
        }
    }
    let (fl, _) = riemann_f(gas, left, p);
    let (fr, _) = riemann_f(gas, right, p);
    let u_star = 0.5 * (left.u_m_s + right.u_m_s) + 0.5 * (fr - fl);
    let left_is_shock = p > left.p_pa;
    let right_is_shock = p > right.p_pa;
    let left_wave_speed = if left_is_shock {
        left.u_m_s
            - a_l * ((gas.gamma + 1.0) / (2.0 * gas.gamma) * p / left.p_pa
                + (gas.gamma - 1.0) / (2.0 * gas.gamma))
                .sqrt()
    } else {
        left.u_m_s - a_l
    };
    let right_wave_speed = if right_is_shock {
        right.u_m_s
            + a_r * ((gas.gamma + 1.0) / (2.0 * gas.gamma) * p / right.p_pa
                + (gas.gamma - 1.0) / (2.0 * gas.gamma))
                .sqrt()
    } else {
        right.u_m_s + a_r
    };
    Ok(RiemannStar {
        p_star_pa: p,
        u_star_m_s: u_star,
        left_is_shock,
        right_is_shock,
        left_wave_speed_m_s: left_wave_speed,
        right_wave_speed_m_s: right_wave_speed,
    })
}

fn star_density(gas: &IdealGas, side: &Primitive, p_star: f64, is_shock: bool) -> f64 {
    if is_shock {
        let mu2 = (gas.gamma - 1.0) / (gas.gamma + 1.0);
        let ratio = p_star / side.p_pa;
        side.rho_kg_m3 * ((ratio + mu2) / (mu2 * ratio + 1.0))
    } else {
        side.rho_kg_m3 * (p_star / side.p_pa).powf(1.0 / gas.gamma)
    }
}

/// Samples the exact solution at `x` (distance from the diaphragm [m])
/// and time `t` [s].
pub fn exact_riemann_sample(
    gas: &IdealGas,
    left: &Primitive,
    right: &Primitive,
    x_m: f64,
    t_s: f64,
) -> Result<Primitive, CompressibleError> {
    if !t_s.is_finite() || t_s <= 0.0 {
        return Err(CompressibleError::BadRiemannTime(t_s));
    }
    if !x_m.is_finite() {
        return Err(CompressibleError::NonFinite {
            x_m,
            field: "x_m",
            value: x_m,
        });
    }
    let star = exact_riemann_star(gas, left, right)?;
    let s = x_m / t_s;
    let rho_star_l = star_density(gas, left, star.p_star_pa, star.left_is_shock);
    let rho_star_r = star_density(gas, right, star.p_star_pa, star.right_is_shock);
    let a_l = (gas.gamma * left.p_pa / left.rho_kg_m3).sqrt();
    let a_r = (gas.gamma * right.p_pa / right.rho_kg_m3).sqrt();

    if s <= star.u_star_m_s {
        if star.left_is_shock {
            if s <= star.left_wave_speed_m_s {
                Ok(*left)
            } else {
                Ok(Primitive {
                    rho_kg_m3: rho_star_l,
                    u_m_s: star.u_star_m_s,
                    p_pa: star.p_star_pa,
                })
            }
        } else {
            let a_star_l = a_l * (star.p_star_pa / left.p_pa).powf((gas.gamma - 1.0) / (2.0 * gas.gamma));
            let head = left.u_m_s - a_l;
            let tail = star.u_star_m_s - a_star_l;
            if s <= head {
                Ok(*left)
            } else if s >= tail {
                Ok(Primitive {
                    rho_kg_m3: rho_star_l,
                    u_m_s: star.u_star_m_s,
                    p_pa: star.p_star_pa,
                })
            } else {
                let u =
                    2.0 / (gas.gamma + 1.0) * (a_l + 0.5 * (gas.gamma - 1.0) * left.u_m_s + s);
                let a = 2.0 / (gas.gamma + 1.0)
                    * (a_l + 0.5 * (gas.gamma - 1.0) * (left.u_m_s - s));
                if a <= 0.0 {
                    return Err(CompressibleError::NonPositiveState {
                        x_m,
                        field: "fan sound speed",
                        value: a,
                    });
                }
                let ratio = a / a_l;
                Ok(Primitive {
                    rho_kg_m3: left.rho_kg_m3 * ratio.powf(2.0 / (gas.gamma - 1.0)),
                    u_m_s: u,
                    p_pa: left.p_pa * ratio.powf(2.0 * gas.gamma / (gas.gamma - 1.0)),
                })
            }
        }
    } else if star.right_is_shock {
        if s >= star.right_wave_speed_m_s {
            Ok(*right)
        } else {
            Ok(Primitive {
                rho_kg_m3: rho_star_r,
                u_m_s: star.u_star_m_s,
                p_pa: star.p_star_pa,
            })
        }
    } else {
        let a_star_r = a_r * (star.p_star_pa / right.p_pa).powf((gas.gamma - 1.0) / (2.0 * gas.gamma));
        let head = right.u_m_s + a_r;
        let tail = star.u_star_m_s + a_star_r;
        if s >= head {
            Ok(*right)
        } else if s <= tail {
            Ok(Primitive {
                rho_kg_m3: rho_star_r,
                u_m_s: star.u_star_m_s,
                p_pa: star.p_star_pa,
            })
        } else {
            let u = 2.0 / (gas.gamma + 1.0)
                * (-a_r + 0.5 * (gas.gamma - 1.0) * right.u_m_s + s);
            let a = 2.0 / (gas.gamma + 1.0)
                * (a_r - 0.5 * (gas.gamma - 1.0) * (right.u_m_s - s));
            if a <= 0.0 {
                return Err(CompressibleError::NonPositiveState {
                    x_m,
                    field: "fan sound speed",
                    value: a,
                });
            }
            let ratio = a / a_r;
            Ok(Primitive {
                rho_kg_m3: right.rho_kg_m3 * ratio.powf(2.0 / (gas.gamma - 1.0)),
                u_m_s: u,
                p_pa: right.p_pa * ratio.powf(2.0 * gas.gamma / (gas.gamma - 1.0)),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sod_states() -> (Primitive, Primitive) {
        (
            Primitive::new(1.0, 0.0, 1.0).unwrap(),
            Primitive::new(0.125, 0.0, 0.1).unwrap(),
        )
    }

    fn sod_initial(cells: usize, length_m: f64) -> Vec<Primitive> {
        let (left, right) = sod_states();
        (0..cells)
            .map(|i| {
                let x = (i as f64 + 0.5) * length_m / cells as f64;
                if x < 0.5 * length_m { left } else { right }
            })
            .collect()
    }

    fn sod_snapshot(cells: usize, limiter: bool) -> Euler1dSnapshot {
        let gas = IdealGas::air();
        let config = Euler1dConfig {
            length_m: 1.0,
            cells,
            cfl: DEFAULT_CFL,
            t_end_s: 0.2,
            max_steps: 500_000,
            limiter,
        };
        let initial = sod_initial(cells, 1.0);
        run_1d_euler(
            gas,
            config,
            &initial,
            Boundary1d::Transmissive,
            Boundary1d::Transmissive,
            None,
        )
        .unwrap()
    }

    fn exact_sod_at(x: f64) -> Primitive {
        let (left, right) = sod_states();
        exact_riemann_sample(&IdealGas::air(), &left, &right, x - 0.5, 0.2).unwrap()
    }

    #[test]
    fn exact_sod_star_matches_the_published_values() {
        let gas = IdealGas::air();
        let (left, right) = sod_states();
        let star = exact_riemann_star(&gas, &left, &right).unwrap();
        assert!(!star.left_is_shock, "left wave of Sod is a rarefaction");
        assert!(star.right_is_shock, "right wave of Sod is a shock");
        assert!((star.p_star_pa - 0.30313).abs() < 1e-4, "p*={}", star.p_star_pa);
        assert!((star.u_star_m_s - 0.92745).abs() < 1e-4, "u*={}", star.u_star_m_s);
        let rho_l = star_density(&gas, &left, star.p_star_pa, star.left_is_shock);
        let rho_r = star_density(&gas, &right, star.p_star_pa, star.right_is_shock);
        assert!((rho_l - 0.42632).abs() < 1e-4, "rho*_L={rho_l}");
        assert!((rho_r - 0.26557).abs() < 1e-4, "rho*_R={rho_r}");
    }

    #[test]
    fn sod_matches_the_exact_solution_and_refines_with_conservation() {
        let gas = IdealGas::air();
        let config1 = Euler1dConfig {
            length_m: 1.0,
            cells: 100,
            cfl: DEFAULT_CFL,
            t_end_s: 0.2,
            max_steps: 500_000,
            limiter: true,
        };
        let initial = sod_initial(100, 1.0);
        let solver0 = Euler1dSolver::new(
            gas,
            config1,
            &initial,
            Boundary1d::Transmissive,
            Boundary1d::Transmissive,
            None,
        )
        .unwrap();
        let mass0 = solver0.mass();
        let energy0 = solver0.total_energy();

        let coarse = sod_snapshot(100, true);
        let fine = sod_snapshot(200, true);

        let l1 = |snap: &Euler1dSnapshot| -> f64 {
            let n = snap.primitive.len();
            let dx = 1.0 / n as f64;
            let sum: f64 = snap
                .primitive
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    let exact = exact_sod_at((i as f64 + 0.5) * dx);
                    (w.rho_kg_m3 - exact.rho_kg_m3).abs() * dx
                })
                .sum();
            sum
        };
        let err_coarse = l1(&coarse);
        let err_fine = l1(&fine);
        println!(
            "sod L1 rho: n=100 {err_coarse:.5e}, n=200 {err_fine:.5e}, ratio {:.2}",
            err_coarse / err_fine
        );
        assert!(err_fine < 0.02, "fine L1 density error {err_fine}");
        assert!(
            err_coarse / err_fine > 1.4,
            "refinement did not reduce the error: {err_coarse} -> {err_fine}"
        );

        // Shock position from the exact star state: the right shock speed
        // times t = 0.2 after the diaphragm at x = 0.5. The numeric
        // pressure jump must be within 2.5 cells of it.
        let (left_sod, right_sod) = sod_states();
        let star = exact_riemann_star(&gas, &left_sod, &right_sod).unwrap();
        let shock_exact = 0.5 + star.right_wave_speed_m_s * 0.2;
        let shock_numeric = (1..200)
            .filter(|i| {
                let x = (*i as f64) / 200.0;
                x > 0.75 && x < 0.95
            })
            .max_by(|a, b| {
                (fine.primitive[*a].p_pa - fine.primitive[*a - 1].p_pa)
                    .abs()
                    .partial_cmp(&(fine.primitive[*b].p_pa - fine.primitive[*b - 1].p_pa).abs())
                    .unwrap()
            })
            .unwrap() as f64
            / 200.0;
        assert!(
            (shock_exact - shock_numeric).abs() < 2.5 / 200.0,
            "shock at {shock_numeric}, exact sampled jump near {shock_exact}"
        );

        // The waves have not reached the domain ends at t=0.2, so the
        // conservative update must conserve mass and total energy.
        assert!((fine.mass - mass0).abs() / mass0 < 1e-12);
        assert!((fine.total_energy_j - energy0).abs() / energy0 < 1e-12);
        assert_eq!(fine.positivity_retries, 0);
    }

    #[test]
    fn normal_shock_jumps_follow_rankine_hugoniot_and_are_captured() {
        let gas = IdealGas::air();
        let gamma = gas.gamma;
        for p_ratio in [4.0_f64, 10.0, 30.0] {
            let left = Primitive::new(1.0, 0.0, p_ratio).unwrap();
            let right = Primitive::new(1.0, 0.0, 1.0).unwrap();
            let star = exact_riemann_star(&gas, &left, &right).unwrap();
            assert!(star.right_is_shock);
            let a_r = (gamma * right.p_pa / right.rho_kg_m3).sqrt();
            let ms = star.right_wave_speed_m_s / a_r;
            assert!(ms > 1.0, "shock Mach number {ms} must be supersonic");
            let p_jump = 1.0 + 2.0 * gamma / (gamma + 1.0) * (ms * ms - 1.0);
            let rho_jump = (gamma + 1.0) * ms * ms / ((gamma - 1.0) * ms * ms + 2.0);
            let rho_post = star_density(&gas, &right, star.p_star_pa, true);
            assert!(
                ((star.p_star_pa / right.p_pa) - p_jump).abs() / p_jump < 1e-9,
                "pressure jump {} vs RH {p_jump}",
                star.p_star_pa / right.p_pa
            );
            assert!(
                ((rho_post / right.rho_kg_m3) - rho_jump).abs() / rho_jump < 1e-9,
                "density jump {} vs RH {rho_jump}",
                rho_post / right.rho_kg_m3
            );
        }

        // Numerical shock capture for the p_ratio = 10 tube (length 2 m,
        // diaphragm at 1 m, t = 0.1 s so the shock stays inside).
        let left = Primitive::new(1.0, 0.0, 10.0).unwrap();
        let right = Primitive::new(1.0, 0.0, 1.0).unwrap();
        let cells = 600usize;
        let length = 2.0;
        let initial: Vec<Primitive> = (0..cells)
            .map(|i| {
                let x = (i as f64 + 0.5) * length / cells as f64;
                if x < 1.0 { left } else { right }
            })
            .collect();
        let config = Euler1dConfig {
            length_m: length,
            cells,
            cfl: DEFAULT_CFL,
            t_end_s: 0.1,
            max_steps: 500_000,
            limiter: true,
        };
        let snap = run_1d_euler(
            gas,
            config,
            &initial,
            Boundary1d::Transmissive,
            Boundary1d::Transmissive,
            None,
        )
        .unwrap();
        let star = exact_riemann_star(&gas, &left, &right).unwrap();
        let rho_post = star_density(&gas, &right, star.p_star_pa, true);
        let shock_x = 1.0 + star.right_wave_speed_m_s * 0.1;
        let dx = length / cells as f64;
        let probe = ((shock_x - 4.0 * dx) / dx).floor() as usize;
        let numeric = snap.primitive[probe];
        println!(
            "shock capture: rho_post exact {rho_post:.5} numeric {:.5}; p_post exact {:.5} numeric {:.5}",
            numeric.rho_kg_m3, star.p_star_pa, numeric.p_pa
        );
        assert!(
            (numeric.rho_kg_m3 - rho_post).abs() / rho_post < 0.02,
            "numeric post-shock density {} vs RH {rho_post}",
            numeric.rho_kg_m3
        );
        assert!(
            (numeric.p_pa - star.p_star_pa).abs() / star.p_star_pa < 0.02,
            "numeric post-shock pressure {} vs star {}",
            numeric.p_pa,
            star.p_star_pa
        );
    }

    #[test]
    fn quasi_1d_nozzle_matches_the_isentropic_area_mach_solution() {
        let gas = IdealGas::air();
        let gamma = gas.gamma;
        let p0 = 101_325.0_f64;
        let t0 = 300.0_f64;
        let r0 = gas.r_gas;

        let area_ratio = |m: f64| -> f64 {
            let expo = (gamma + 1.0) / (2.0 * (gamma - 1.0));
            (1.0 / m) * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * m * m)).powf(expo)
        };
        let mach_from_area = |ratio: f64, subsonic: bool| -> f64 {
            let (mut lo, mut hi) = if subsonic { (1e-8, 1.0) } else { (1.0, 20.0) };
            for _ in 0..120 {
                let mid = 0.5 * (lo + hi);
                let f = area_ratio(mid) - ratio;
                if (f > 0.0) == subsonic { lo = mid } else { hi = mid }
            }
            0.5 * (lo + hi)
        };
        let state_at_mach = |m: f64| -> Primitive {
            let temp = t0 / (1.0 + 0.5 * (gamma - 1.0) * m * m);
            let p = p0 * (temp / t0).powf(gamma / (gamma - 1.0));
            let rho = p / (r0 * temp);
            let u = m * (gamma * r0 * temp).sqrt();
            Primitive {
                rho_kg_m3: rho,
                u_m_s: u,
                p_pa: p,
            }
        };

        let length = 1.0_f64;
        let cells = 120usize;
        let area = |x: f64| -> f64 { 1.8 + 1.2 * (1.0 - x / length).powi(2) };
        let m_in = 0.3_f64;
        let a_star = area(0.0) / area_ratio(m_in);
        let m_exit = mach_from_area(area(length) / a_star, true);
        let inlet = state_at_mach(m_in);
        let exit = state_at_mach(m_exit);
        let initial = vec![inlet; cells];
        let quasi = Quasi1dArea::from_function(length, cells, area).unwrap();
        let config = Euler1dConfig {
            length_m: length,
            cells,
            cfl: DEFAULT_CFL,
            t_end_s: 0.15,
            max_steps: 400_000,
            limiter: true,
        };
        let snap = run_1d_euler(
            gas,
            config,
            &initial,
            Boundary1d::FixedState(inlet),
            Boundary1d::SubsonicOutlet {
                pressure_pa: exit.p_pa,
            },
            Some(quasi.clone()),
        )
        .unwrap();

        let dx = length / cells as f64;
        let mut mdot_min = f64::INFINITY;
        let mut mdot_max = f64::NEG_INFINITY;
        let mut sq_error = 0.0;
        let mut p_sq = 0.0;
        for (i, w) in snap.primitive.iter().enumerate() {
            let x = (i as f64 + 0.5) * dx;
            let a = area(x);
            let m = mach_from_area(a / a_star, true);
            let exact = state_at_mach(m);
            let mdot = w.rho_kg_m3 * w.u_m_s * a;
            mdot_min = mdot_min.min(mdot);
            mdot_max = mdot_max.max(mdot);
            sq_error += (w.p_pa - exact.p_pa).powi(2);
            p_sq += exact.p_pa.powi(2);
        }
        let mdot_mid = 0.5 * (mdot_min + mdot_max);
        let spread = (mdot_max - mdot_min) / mdot_mid;
        let rel_p = (sq_error / p_sq).sqrt();
        println!(
            "nozzle: M_exit exact {m_exit:.4}, mass-flux spread {spread:.3e}, pressure rel L2 {rel_p:.3e}, steps {}",
            snap.steps
        );
        assert!(spread < 1e-3, "mass flux is not steady: spread {spread}");
        assert!(rel_p < 0.03, "nozzle pressure rel L2 error {rel_p}");
        // Mass-flow level against the analytic value at the inlet.
        let mdot_analytic = inlet.rho_kg_m3 * inlet.u_m_s * area(0.0);
        assert!(
            (mdot_mid - mdot_analytic).abs() / mdot_analytic < 0.02,
            "mass flow {mdot_mid} vs analytic {mdot_analytic}"
        );
    }

    #[test]
    fn periodic_uniform_flow_is_preserved_and_conserves_mass_and_energy() {
        let gas = IdealGas::air();
        let w = Primitive::new(1.2, 50.0, 101_325.0).unwrap();
        let cells = 32usize;
        let config = Euler1dConfig {
            length_m: 1.0,
            cells,
            cfl: DEFAULT_CFL,
            t_end_s: 0.01,
            max_steps: 100_000,
            limiter: true,
        };
        let initial = vec![w; cells];
        let mut solver = Euler1dSolver::new(
            gas,
            config,
            &initial,
            Boundary1d::Periodic,
            Boundary1d::Periodic,
            None,
        )
        .unwrap();
        let m0 = solver.mass();
        let e0 = solver.total_energy();
        let snap = solver.solve().unwrap();
        assert!((snap.mass - m0).abs() / m0 < 1e-12);
        assert!((snap.total_energy_j - e0).abs() / e0 < 1e-12);
        for (i, state) in snap.primitive.iter().enumerate() {
            assert!((state.rho_kg_m3 - w.rho_kg_m3).abs() < 1e-11, "cell {i} rho");
            assert!((state.u_m_s - w.u_m_s).abs() < 1e-10, "cell {i} u");
            assert!((state.p_pa - w.p_pa).abs() < 1e-7, "cell {i} p");
        }
    }

    #[test]
    fn a_characteristic_outlet_reflects_less_than_a_wall() {
        let gas = IdealGas::air();
        let p0 = 101_325.0_f64;
        let rho0 = 1.225_f64;
        let a0 = (gas.gamma * p0 / rho0).sqrt();
        let eps = 1e-3;
        let cells = 400usize;
        let length = 1.0_f64;
        let initial: Vec<Primitive> = (0..cells)
            .map(|i| {
                let x = (i as f64 + 0.5) * length / cells as f64;
                let d = (x - 0.75) / 0.03;
                let bump = (-d * d).exp();
                let p = p0 * (1.0 + eps * bump);
                let dp = p - p0;
                Primitive {
                    rho_kg_m3: rho0 * (1.0 + eps * bump),
                    u_m_s: dp / (rho0 * a0),
                    p_pa: p,
                }
            })
            .collect();
        let config = Euler1dConfig {
            length_m: length,
            cells,
            cfl: DEFAULT_CFL,
            t_end_s: 0.003,
            max_steps: 200_000,
            limiter: true,
        };
        let probe = (0.5 * cells as f64) as usize;
        let run = |right_bc: Boundary1d| -> f64 {
            let mut solver = Euler1dSolver::new(
                gas,
                config,
                &initial,
                Boundary1d::Transmissive,
                right_bc,
                None,
            )
            .unwrap();
            let _ = solver.primitive().unwrap();
            let mut after_wave = 0.0_f64;
            while solver.time_s() < config.t_end_s {
                solver.step().unwrap();
                // The pulse sits at x = 0.75, so the incident wave passes the
                // x = 0.5 probe near t = 0.00074 and the wall reflection
                // returns near t = 0.0022; the window after 0.0015 holds the
                // reflected signal only, and the left-boundary reflection
                // cannot reach the probe before t = 0.0037.
                if solver.time_s() > 0.0015 {
                    let p = solver.primitive().unwrap()[probe].p_pa;
                    after_wave = after_wave.max((p - p0).abs());
                }
            }
            after_wave / (p0 * eps)
        };
        let wall_ratio = run(Boundary1d::ReflectiveWall);
        let outlet_ratio = run(Boundary1d::CharacteristicOutlet { back_pressure_pa: p0 });
        println!("reflection ratio at x=0.5: wall {wall_ratio:.3}, outlet {outlet_ratio:.3}");
        assert!(wall_ratio > 0.5, "wall reflection ratio {wall_ratio}");
        assert!(outlet_ratio < 0.25, "outlet reflection ratio {outlet_ratio}");
        assert!(
            outlet_ratio < 0.4 * wall_ratio,
            "outlet {outlet_ratio} vs wall {wall_ratio}"
        );
    }

    #[test]
    fn invalid_inputs_are_refused_by_name() {
        assert!(matches!(
            Primitive::new(0.0, 0.0, 1.0),
            Err(CompressibleError::NonPositiveState { .. })
        ));
        assert!(matches!(
            Primitive::new(1.0, f64::NAN, 1.0),
            Err(CompressibleError::NonFinite { .. })
        ));
        assert!(matches!(
            IdealGas::new(0.9, 287.0),
            Err(CompressibleError::BadGas { .. })
        ));
        let gas = IdealGas::air();
        let w = Primitive::new(1.0, 0.0, 1.0).unwrap();
        let bad = Euler1dConfig {
            length_m: 1.0,
            cells: 4,
            cfl: 1.5,
            t_end_s: 0.1,
            max_steps: 10,
            limiter: true,
        };
        assert!(matches!(
            Euler1dSolver::new(
                gas,
                bad,
                &[w; 4],
                Boundary1d::Transmissive,
                Boundary1d::Transmissive,
                None
            ),
            Err(CompressibleError::BadCfl(_))
        ));
        let ok = Euler1dConfig {
            cfl: 0.4,
            ..bad
        };
        assert!(matches!(
            Euler1dSolver::new(
                gas,
                ok,
                &[w; 3],
                Boundary1d::Transmissive,
                Boundary1d::Transmissive,
                None
            ),
            Err(CompressibleError::InitialLength { .. })
        ));
        assert!(matches!(
            Euler1dSolver::new(
                gas,
                ok,
                &[w; 4],
                Boundary1d::Periodic,
                Boundary1d::Transmissive,
                None
            ),
            Err(CompressibleError::PeriodicMismatch { .. })
        ));
        assert!(matches!(
            exact_riemann_sample(&gas, &w, &w, 0.0, 0.0),
            Err(CompressibleError::BadRiemannTime(_))
        ));
    }
}
