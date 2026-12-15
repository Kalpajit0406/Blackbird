//! Electric / analog / digital circuit simulation (Job F of the approved
//! audit plan). Hand-written Modified Nodal Analysis (MNA) — no new
//! dependencies beyond the workspace set.
//!
//! - Linear: R, C, L, independent V/I sources (DC, sine, square).
//! - Nonlinear (Newton-linearised each iteration): diode (Shockley),
//!   NPN/PNP BJT (Ebers-Moll-flavoured exponential model with smooth
//!   saturation), NMOS/PMOS (Shichman-Hodges level-1), ideal op-amp
//!   macromodel (finite gain + supply clamp).
//! - Analyses: DC operating point, transient (backward Euler /
//!   trapezoidal), AC sweep (linearised at the operating point).
//! - Digital: event-driven gates (NOT/AND/OR/NAND/NOR/XOR/BUF) with
//!   propagation delay; gate outputs are ideal voltage sources so they
//!   drive analog RC loads in the same time loop (analog+digital coupling).
//! - `MotorModel`: brushed DC motor (R, L, back-EMF, inertia, viscous +
//!   Coulomb load) with thrust = Ct * omega^2 for the drone coupling demo.
//!
//! References: Nagel, "SPICE" (1973) MNA formulation; Shichman & Hodges
//! (1968) MOSFET level-1; standard Ebers-Moll BJT equations.
//!
//! # MODEL_LIMITS — what these devices do not do
//!
//! Every model here is the level-1 form named above. The limits below are
//! deliberate and are what a result may not be excused with; none of them is
//! silently approximated, and a circuit whose answer depends on one of them is
//! outside what this module can say:
//!
//! - **Diode**: Shockley conduction only. No reverse breakdown (Zener or
//!   avalanche), no series resistance, no junction capacitance, no
//!   recombination current. A reverse-biased diode therefore stays at `-Is`
//!   however far past its breakdown voltage it is driven; a clamp or avalanche
//!   circuit is not modelled, not even wrongly.
//! - **BJT**: forward-active Ebers-Moll with a smooth saturation factor. Reverse
//!   active is zero, the base-collector diode is not a separate junction, and
//!   there are no junction or diffusion capacitances, so there is no stored
//!   charge, no switching time and no `f_T`. A saturated transistor's stored
//!   charge (the reason a real one is slow to turn off) does not exist here.
//! - **MOSFET**: Shichman-Hodges level-1. No subthreshold conduction, no gate or
//!   body capacitance, no body diode, no mobility degradation, and `k` /
//!   `vth` do not move with temperature. The device is symmetric: with the
//!   drain below the source the model swaps the terminals, as a level-1 device
//!   does.
//! - **Op-amp**: finite gain and a hard output clamp at `vss`/`vdd` (the
//!   *saturation limits*, not the supply pins). Zero output impedance, infinite
//!   bandwidth, no slew rate, no input bias current, no common-mode range and
//!   no output current limit. AC analysis linearises at the DC operating point,
//!   and a saturated stage is linearised with zero gain.
//! - **Mutual**: ideal coupling `M = k sqrt(L1 L2)` with a dot convention. No
//!   leakage beyond `k`, no core saturation, no winding capacitance.
//! - **Integration**: backward Euler or trapezoidal at a fixed `dt` supplied by
//!   the caller, with no local truncation control and no step rejection. A
//!   transient's accuracy is a property of the `dt` chosen, not of this module.
//! - **Convergence**: undamped Newton with a 1 V-per-iteration node-step guard
//!   and a fixed iteration cap that returns [`CircuitError::NoConverge`] by
//!   name. There is no `gmin` stepping and no source stepping; a circuit that
//!   needs either is refused rather than given a plausible wrong answer.
//! - **Digital**: ideal event-driven gates with a propagation delay. No rise
//!   time, no drive strength, no metastability; a delay-free feedback loop is
//!   refused by [`DigitalCircuit::validate`].


use std::cmp::Ordering;
use std::collections::BinaryHeap;
use serde::{Deserialize, Serialize};

pub mod device_hook;

pub use device_hook::{
    DeviceEdit, DeviceHookError, DeviceKind, DevicePoint, DeviceStampHook, require_finite,
};

pub type NodeId = usize;
pub const GND: NodeId = 0;
const VT: f64 = 0.025852;
/// Relative step of the numeric Jacobian used to linearise every nonlinear
/// device, as a fraction of the perturbed node's own voltage.
///
/// The Jacobian is built by a one-sided difference of the terminal currents.
/// The step used to be a fixed `1e-6` volts, which is a *different* relative
/// step for every circuit: `1.6e-6` of a 0.6 V diode drop (fine) but `2.5e-9`
/// of a 400 V transistor collector (a subtraction of two nearly equal numbers,
/// where the difference is dominated by round-off in `exp`). Scaling by the
/// node voltage keeps the step at the same significance everywhere, and it is
/// still small against [`VT`], the scale on which these exponentials bend.
const JACOBIAN_STEP_REL: f64 = 1.0e-6;

/// Voltage below which the finite-difference step stops shrinking, in volts.
///
/// Every device in this module is exponential on the scale of [`VT`] (25.9 mV),
/// so near zero volts the step must stay a fixed small *absolute* quantity
/// rather than tend to zero with the voltage: `1e-6 V` is 4e-5 of `VT`, a
/// one-sided step small enough to be a derivative and far above the round-off of
/// a potential stored at order 1 V. This is a numerical scale for the
/// difference, not a clamp on any device voltage.
const JACOBIAN_VOLTAGE_SCALE_V: f64 = 1.0; // thermal voltage at ~300 K [V]

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum SourceWave {
    #[default]
    Dc,
    Sine { amplitude_v: f64, freq_hz: f64, phase_rad: f64 },
    Square { amplitude_v: f64, freq_hz: f64, duty: f64 },
}

impl SourceWave {
    /// Instantaneous source value at time `t`.
    ///
    /// Returns an error for a wave that cannot describe a waveform instead of
    /// flooring it. The old body used `freq_hz.max(1e-9)`, so a "sine" written
    /// at 0 Hz became a 1 GHz sine aliased to a constant, which read as a solved
    /// DC bias rather than a netlist mistake. Every analysis entry point also
    /// validates the elements, so this is the second line of defence for a
    /// direct caller.
    pub fn value_at(&self, dc: f64, t: f64) -> Result<f64, CircuitError> {
        self.check_shape()?;
        if !t.is_finite() {
            return Err(CircuitError::Invalid(format!(
   "source time t = {t} is not a finite number of seconds"
            )));
        }
        Ok(match *self {
            SourceWave::Dc => dc,
            SourceWave::Sine { amplitude_v, freq_hz, phase_rad } => {
                amp_sine(amplitude_v, freq_hz, phase_rad, t)
            }
            SourceWave::Square { amplitude_v, freq_hz, duty } => {
                // `freq_hz` is positive and finite here (checked above), so the
                // period is a real period and the phase is not a `/ 0` artefact.
                let period = 1.0 / freq_hz;
                let ph = (t / period).fract();
                if ph < duty { amplitude_v } else { -amplitude_v }
            }
        })
    }
}

fn amp_sine(a: f64, f: f64, ph: f64, t: f64) -> f64 {
    a * (2.0 * std::f64::consts::PI * f * t + ph).sin()
}

impl SourceWave {
    /// A sine at 0 Hz is a constant, and a square at 0 Hz has no period; both
    /// were silently floored to `1e-9` Hz, so a mistyped frequency produced a
    /// flat trace that looked like a solved DC bias.
    /// Shape checks that do not need an element index.
    fn check_shape(&self) -> Result<(), CircuitError> {
        match self {
            SourceWave::Dc => Ok(()),
            SourceWave::Sine { amplitude_v, freq_hz, phase_rad } => {
                if !amplitude_v.is_finite() || !phase_rad.is_finite() {
                    return Err(CircuitError::Invalid(format!(
   "a sine wave has a non-finite amplitude ({amplitude_v}) or phase ({phase_rad})"
                    )));
                }
                if !freq_hz.is_finite() || *freq_hz <= 0.0 {
                    return Err(CircuitError::Invalid(format!(
   "a sine wave needs a positive, finite frequency, got {freq_hz} Hz"
                    )));
                }
                Ok(())
            }
            SourceWave::Square { amplitude_v, freq_hz, duty } => {
                if !amplitude_v.is_finite() {
                    return Err(CircuitError::Invalid(format!(
   "a square wave has a non-finite amplitude ({amplitude_v})"
                    )));
                }
                if !duty.is_finite() || *duty <= 0.0 || *duty >= 1.0 {
                    return Err(CircuitError::Invalid(format!(
   "a square wave duty must be strictly inside (0, 1), got {duty}"
                    )));
                }
                if !freq_hz.is_finite() || *freq_hz <= 0.0 {
                    return Err(CircuitError::Invalid(format!(
   "a square wave needs a positive, finite frequency, got {freq_hz} Hz"
                    )));
                }
                Ok(())
            }
        }
    }

    fn validate(&self, i: usize) -> Result<(), CircuitError> {
        let freq_ok = |freq_hz: f64, kind: &str| -> Result<(), CircuitError> {
            if !freq_hz.is_finite() || freq_hz <= 0.0 {
                return Err(CircuitError::Invalid(format!(
   "element {i} ({kind}) has freq_hz = {freq_hz}; a waveform needs a positive \
  finite frequency"
                )));
            }
            Ok(())
        };
        match self {
            SourceWave::Dc => Ok(()),
            SourceWave::Sine { amplitude_v, freq_hz, phase_rad } => {
                if !amplitude_v.is_finite() {
                    return Err(CircuitError::Invalid(format!(
   "element {i} (sine amplitude_v) is {amplitude_v}, not a finite number"
                    )));
                }
                if !phase_rad.is_finite() {
                    return Err(CircuitError::Invalid(format!(
   "element {i} (sine phase_rad) is {phase_rad}, not a finite number"
                    )));
                }
  freq_ok(*freq_hz, "sine frequency")
            }
            SourceWave::Square { amplitude_v, freq_hz, duty } => {
                if !amplitude_v.is_finite() {
                    return Err(CircuitError::Invalid(format!(
   "element {i} (square amplitude_v) is {amplitude_v}, not a finite number"
                    )));
                }
                if !duty.is_finite() || *duty <= 0.0 || *duty >= 1.0 {
                    return Err(CircuitError::Invalid(format!(
   "element {i} (square duty) must be strictly inside (0, 1), got {duty}"
                    )));
                }
  freq_ok(*freq_hz, "square frequency")
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Element {
    Resistor { a: NodeId, b: NodeId, ohms: f64 },
    Capacitor { a: NodeId, b: NodeId, farads: f64 },
    Inductor { a: NodeId, b: NodeId, henrys: f64 },
    VoltageSource { a: NodeId, b: NodeId, dc_v: f64, #[serde(default)] wave: SourceWave, #[serde(default)] ac_v: f64 },
    CurrentSource {
        from: NodeId,
        to: NodeId,
        /// DC value (or waveform offset) in amperes.
        amps: f64,
        /// AC-analysis phasor amplitude in amperes.
        #[serde(default)]
        ac_a: f64,
        /// Transient waveform added on top of `amps`; defaults to DC so old
        /// netlists parse unchanged.
        #[serde(default)]
        wave: SourceWave,
    },
    /// Anode a, cathode b.
    Diode { a: NodeId, b: NodeId, is_a: f64, n: f64 },
    /// collector, base, emitter. betaF, is_a.
    BjtNpn { c: NodeId, b: NodeId, e: NodeId, beta: f64, is_a: f64 },
    BjtPnp { c: NodeId, b: NodeId, e: NodeId, beta: f64, is_a: f64 },
    /// drain, gate, source. k = (k'/2)(W/L) [A/V^2], vt threshold.
    MosfetN { d: NodeId, g: NodeId, s: NodeId, k: f64, vth_v: f64, lambda: f64 },
    MosfetP { d: NodeId, g: NodeId, s: NodeId, k: f64, vth_v: f64, lambda: f64 },
    /// out, +in, -in. Gain A, supplies clamp.
    OpAmp { out: NodeId, p: NodeId, n: NodeId, gain: f64, vss: f64, vdd: f64 },
    /// Coupled inductors: `first` and `second` are indices into `elements` of the
    /// two `Inductor` branches, and `henrys_m` is the mutual inductance.
    ///
    /// The dot convention is the branch's own reference direction: current
    /// enters node `a` of an inductor on its dotted terminal. So the coupling is
    /// positive when the two `a` nodes are both dotted (`reverse_dot = false`)
    /// and negative when the second inductor's dot is at its `b` node.
    ///
    /// A transformer or a coupled choke cannot be built without this: `L` alone
    /// is a standalone branch, so two windings on one core were two unrelated
    /// inductors. `|M| < sqrt(L1 * L2)` is required; anything larger is not a
    /// passive network and is refused by name.
    Mutual {
        first: usize,
        second: usize,
        henrys_m: f64,
        #[serde(default)]
        reverse_dot: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integration {
    BackwardEuler,
    Trapezoidal,
}

#[derive(Debug, thiserror::Error)]
pub enum CircuitError {
    #[error("singular circuit matrix at {0}")]
    Singular(String),
    #[error("newton iteration did not converge for {0}")]
    NoConverge(String),
    #[error("invalid element: {0}")]
    Invalid(String),
    #[error("invalid model: {0}")]
    InvalidModel(String),
    #[error(
        "unknown net '{name}'; the netlist carries {known}. A misspelled net used to read as a \\
         silent logic low, which is indistinguishable from a net that is genuinely low"
    )]
    UnknownNet {
        /// The name that was asked for.
        name: String,
        /// The nets the netlist actually carries, comma separated.
        known: String,
    },
    /// A device hook refused to answer, or answered with something the solver
    /// cannot stamp. The solve stops; it never falls back to the built-in law,
    /// which would report a modded run as an unmodded one.
    #[error("{0}")]
    Hook(#[from] DeviceHookError),
}

pub struct Circuit {
    pub elements: Vec<Element>,
    pub n_nodes: usize,
}

#[derive(Clone, Copy, Debug)]
struct CapState {
    v_prev: f64,
    i_prev: f64,
}

pub struct TransientState {
    cap_states: std::collections::HashMap<usize, CapState>,
    ind_currents: std::collections::HashMap<usize, (f64, f64)>,
    ind_voltages: std::collections::HashMap<usize, f64>,
    prev_next_v: f64,
    t: f64,
    pub last_solution: Vec<f64>,
}

impl Default for TransientState {
    fn default() -> Self {
        Self::new()
    }
}

impl TransientState {
    pub fn new() -> Self {
        Self { cap_states: Default::default(), ind_currents: Default::default(), ind_voltages: Default::default(), prev_next_v: 0.0, t: 0.0, last_solution: vec![0.0] }
    }
    pub fn time(&self) -> f64 { self.t }
}

impl Circuit {
    pub fn new(n_nodes: usize) -> Self {
        Self { elements: Vec::new(), n_nodes: n_nodes.max(1) }
    }
    pub fn add(&mut self, e: Element) {
        self.elements.push(e);
    }

    /// Refuse an element whose value cannot describe a real device.
    ///
    /// Every element used to be built with a silent floor instead of a check -
    /// `ohms.max(1e-12)`, `henrys.max(1e-15)`, `kt.max(1e-15)`, `freq.max(1e-9)` -
    /// so a negative resistance ran as a near-short, a negative inductance as a
    /// near-short, and a 0 Hz "sine" as a constant zero. An op-amp with
    /// `vss > vdd` was worse than wrong: `f64::clamp` **panics** on an inverted
    /// range, so a mistyped supply killed the solve instead of being reported.
    ///
    /// A zero value is legal where it means an ideal element (0 ohm is a short,
    /// 0 farad is an open); a negative one is not physical in this device set and
    /// is named with its index so the netlist can be fixed.
    pub fn validate_elements(&self) -> Result<(), CircuitError> {
        // `n_nodes` is a public field, so a struct literal can build a circuit
        // with zero nodes; `size()` then underflows `n_nodes - 1` and panics
        // (or requests an absurd allocation in release). Node 0 is ground, so
        // the minimum is one node.
        if self.n_nodes == 0 {
            return Err(CircuitError::Invalid(
                "circuit declares 0 nodes; node 0 is ground, so n_nodes must be at least 1"
                    .to_string(),
            ));
        }
        let finite = |i: usize, field: &str, value: f64| -> Result<(), CircuitError> {
            if value.is_finite() {
                Ok(())
            } else {
                Err(CircuitError::Invalid(format!(
   "element {i} ({field}) is {value}, which is not a finite number"
                )))
            }
        };
        let non_negative = |i: usize, field: &str, value: f64| -> Result<(), CircuitError> {
            finite(i, field, value)?;
            if value < 0.0 {
                return Err(CircuitError::Invalid(format!(
   "element {i} ({field}) is {value}, but this device set has no negative {field}; a negative value used to be floored to a tiny positive one and solved as a near-short"
                )));
            }
            Ok(())
        };
        let positive = |i: usize, field: &str, value: f64| -> Result<(), CircuitError> {
            finite(i, field, value)?;
            if value <= 0.0 {
                return Err(CircuitError::Invalid(format!(
   "element {i} ({field}) must be positive, got {value}"
                )));
            }
            Ok(())
        };
        // A node past `n_nodes` used to alias a branch current or run off the
        // unknown vector: `v_of` returned amperes as volts, or panicked.
        let node_ok = |i: usize, field: &str, node: NodeId| -> Result<(), CircuitError> {
            if node >= self.n_nodes {
                return Err(CircuitError::Invalid(format!(
   "element {i} ({field}) references node {node}, but the circuit declares {} node(s) (0..{}); raise `Circuit::new(n_nodes)` or fix the netlist",
                    self.n_nodes,
                    self.n_nodes.saturating_sub(1)
                )));
            }
            Ok(())
        };
        for (i, e) in self.elements.iter().enumerate() {
            match e {
                Element::Resistor { a, b, .. }
                | Element::Capacitor { a, b, .. }
                | Element::Inductor { a, b, .. }
                | Element::VoltageSource { a, b, .. }
                | Element::Diode { a, b, .. } => {
  node_ok(i, "a", *a)?;
  node_ok(i, "b", *b)?;
                }
                Element::CurrentSource { from, to, .. } => {
  node_ok(i, "from", *from)?;
  node_ok(i, "to", *to)?;
                }
                Element::BjtNpn { c, b, e: em, .. } | Element::BjtPnp { c, b, e: em, .. } => {
  node_ok(i, "c", *c)?;
  node_ok(i, "b", *b)?;
  node_ok(i, "e", *em)?;
                }
                Element::MosfetN { d, g, s: src, .. } | Element::MosfetP { d, g, s: src, .. } => {
  node_ok(i, "d", *d)?;
  node_ok(i, "g", *g)?;
  node_ok(i, "s", *src)?;
                }
                Element::OpAmp { out, p, n, .. } => {
  node_ok(i, "out", *out)?;
  node_ok(i, "p", *p)?;
  node_ok(i, "n", *n)?;
                }
                // A coupling is a relation between two existing branches, so it
                // adds no node of its own; the pair and the passivity bound are
                // checked in the value pass below.
                Element::Mutual { .. } => {}
            }
            match e {
                Element::Resistor { ohms, .. } => {
                    // `1.0 / ohms` is stamped straight into the matrix, and the
                    // old `ohms.max(1e-12)` turned a 0 ohm resistor into a 1e12 S
                    // conductor - a "short" that was really a 1 pS resistor.
                    // SPICE refuses a zero resistor for the same reason: the
                    // ideal short is a 0 V voltage source.
  positive(i, "ohms", *ohms)?;
                }
                Element::Capacitor { farads, .. } => {
                    // 0 F is a legal open circuit; a negative capacitance is not
                    // a physical device in this set.
  non_negative(i, "farads", *farads)?;
                }
                Element::Inductor { henrys, .. } => {
                    // The companion model stamps `dt / henrys` and `1 / henrys`;
                    // `henrys.max(1e-15)` made a 0 H inductor a near-short with no
                    // warning. A 0 H inductor is a 0 V source.
  positive(i, "henrys", *henrys)?;
                }
                Element::VoltageSource { dc_v, wave, ac_v, .. } => {
  finite(i, "dc_v", *dc_v)?;
  finite(i, "ac_v", *ac_v)?;
                    wave.validate(i)?;
                }
                Element::CurrentSource { amps, ac_a, wave, .. } => {
  finite(i, "amps", *amps)?;
  finite(i, "ac_a", *ac_a)?;
                    wave.validate(i)?;
                }
                Element::Diode { is_a, n, .. } => {
  positive(i, "is_a", *is_a)?;
  positive(i, "n", *n)?;
                }
                Element::BjtNpn { beta, is_a, .. } | Element::BjtPnp { beta, is_a, .. } => {
  positive(i, "beta", *beta)?;
  positive(i, "is_a", *is_a)?;
                }
                Element::MosfetN { k, vth_v, lambda, .. }
                | Element::MosfetP { k, vth_v, lambda, .. } => {
  positive(i, "k", *k)?;
  finite(i, "vth_v", *vth_v)?;
  non_negative(i, "lambda", *lambda)?;
                }
                Element::Mutual {
                    first,
                    second,
                    henrys_m,
                    ..
                } => {
                    finite(i, "henrys_m", *henrys_m)?;
                    let l_of = |idx: usize, which: &str| -> Result<f64, CircuitError> {
                        match self.elements.get(idx) {
                            Some(Element::Inductor { henrys, .. }) => Ok(*henrys),
                            Some(_) => Err(CircuitError::Invalid(format!(
                                "element {i} (mutual.{which}) points at element {idx}, which is \
                                 not an Inductor; a mutual inductance couples two inductors"
                            ))),
                            None => Err(CircuitError::Invalid(format!(
                                "element {i} (mutual.{which}) points at element {idx}, but the \
                                 circuit has {} element(s)",
                                self.elements.len()
                            ))),
                        }
                    };
                    let l1 = l_of(*first, "first")?;
                    let l2 = l_of(*second, "second")?;
                    if *first == *second {
                        return Err(CircuitError::Invalid(format!(
                            "element {i} (mutual) couples element {first} to itself; the coupling \
                             coefficient of one winding with itself is its own inductance, not a \
                             mutual term"
                        )));
                    }
                    // A coupling larger than the geometric mean of the two
                    // inductances has k > 1, which no passive pair of windings
                    // can have.
                    let limit = (l1 * l2).sqrt();
                    if henrys_m.abs() >= limit {
                        return Err(CircuitError::Invalid(format!(
                            "element {i} (mutual.henrys_m) is {henrys_m} H, but |M| must be below \
                             sqrt(L1*L2) = {limit:.6} H for the pair to be a passive network \
                             (coupling coefficient below 1)"
                        )));
                    }
                }
                Element::OpAmp { gain, vss, vdd, .. } => {
  positive(i, "gain", *gain)?;
  finite(i, "vss", *vss)?;
  finite(i, "vdd", *vdd)?;
                    if vdd <= vss {
                        // The saturation clamp is `clamp(vss, vdd)`, and
                        // `f64::clamp` panics when the range is inverted.
                        return Err(CircuitError::Invalid(format!(
   "element {i} (OpAmp) has vdd = {vdd} below vss = {vss}; the output clamp needs vdd > vss"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn branch_elements(&self) -> Vec<usize> {
        self.elements.iter().enumerate().filter_map(|(i, e)| match e {
            Element::VoltageSource { .. } | Element::OpAmp { .. } | Element::Inductor { .. } => Some(i),
            _ => None,
        }).collect()
    }

    fn size(&self) -> usize {
        self.n_nodes.saturating_sub(1) + self.branch_elements().len()
    }

    fn idx(&self, node: NodeId) -> Option<usize> {
        // Bounds-checked. `Some(node - 1)` alone meant a node past the end read
        // whatever followed the node block in the unknown vector - which is a
        // branch current, so a mistyped node silently returned amperes as volts
        // (and panicked once it ran off the vector). `validate_elements` names
        // the element, so this is the second line of defence.
        if node == 0 || node >= self.n_nodes {
            None
        } else {
            Some(node - 1)
        }
    }

    /// Present node voltage for unknown-vector indexing (ground = 0).
    fn v_of(&self, x: &[f64], node: NodeId) -> f64 {
        self.idx(node).map(|i| x[i]).unwrap_or(0.0)
    }

    fn stamp_conductance(&self, a_mat: &mut [Vec<f64>], na: NodeId, nb: NodeId, g: f64) {
        if let Some(i) = self.idx(na) {
            if let Some(j) = self.idx(nb) { a_mat[i][j] -= g; }
            a_mat[i][i] += g;
        }
        if let Some(j) = self.idx(nb) {
            if let Some(i) = self.idx(na) { a_mat[j][i] -= g; }
            a_mat[j][j] += g;
        }
    }

    fn solve_linear(a_in: &[Vec<f64>], z_in: &[f64]) -> Result<Vec<f64>, CircuitError> {
        #[allow(clippy::needless_range_loop)]
        fn eliminate(a: &mut [Vec<f64>], n: usize) -> Result<(), CircuitError> {
            for col in 0..n {
                let mut piv = col;
                let mut best = a[col][col].abs();
                for r in (col + 1)..n {
                    if a[r][col].abs() > best { best = a[r][col].abs(); piv = r; }
                }
                if best < 1e-14 {
                    return Err(CircuitError::Singular(format!("column {col}")));
                }
                if piv != col { a.swap(piv, col); }
                for r in (col + 1)..n {
                    let f = a[r][col] / a[col][col];
                    if f != 0.0 {
                        for c in col..=n { let av = a[col][c] * f; a[r][c] -= av; }
                    }
                }
            }
            Ok(())
        }
        let n = z_in.len();
        if n == 0 { return Ok(Vec::new()); }
        let mut a: Vec<Vec<f64>> = a_in.iter().map(|r| r.iter().chain(std::iter::once(&0.0)).copied().collect()).collect();
        for i in 0..n { a[i][n] = z_in[i]; }
        if a.iter().any(|r| r.iter().all(|v| v.abs() < 1e-300)) {
            return Err(CircuitError::Singular("empty row".into()));
        }
        eliminate(&mut a, n)?;
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = a[i][n];
            for c in (i + 1)..n { s -= a[i][c] * x[c]; }
            x[i] = s / a[i][i];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CircuitError::Singular("non-finite solution".into()));
        }
        Ok(x)
    }

    /// The built-in terminal currents (terminal currents ENTERING the device) for
    /// the nonlinear elements, as a function of a voltage guess vector.
    ///
    /// This is the one current law the Newton Jacobian and the AC small-signal
    /// both differentiate, and it is the law a [`DeviceStampHook`] replaces: see
    /// [`Circuit::device_currents`].
    ///
    /// PN-junction voltages passed through a smooth limiter (SPICE
    /// `fjlim`-style hard clamp at 10*VT above the previous iterate is
    /// unnecessary because we evaluate at the guess; instead clamp the
    /// exponent argument so currents stay finite during Newton).
    fn device_currents_builtin(&self, e: &Element, x: &[f64]) -> Vec<(NodeId, f64)> {
        let v = |nd: NodeId| self.v_of(x, nd);
        match *e {
            Element::Diode { a, b, is_a, n } => {
                let vd = v(a) - v(b);
                let i = is_a * ((vd / (n * VT)).exp().min(1e30) - 1.0);
                vec![(a, i), (b, -i)]
            }
            Element::BjtNpn { c, b, e, beta, is_a } => {
                let (ib, ic) = bjt_currents(v(b) - v(e), v(c) - v(e), beta, is_a);
                vec![(c, ic), (b, ib), (e, -(ib + ic))]
            }
            Element::BjtPnp { c, b, e, beta, is_a } => {
                // `bjt_currents` returns forward-active magnitudes, so it is
                // given the emitter-referenced voltages (`veb`, `vec`). The
                // **stamp** is what makes it a PNP: current enters the emitter
                // and leaves the collector and the base, the opposite of the NPN
                // stamp. It used to return the NPN pattern with the PNP
                // magnitudes - the right current on the wrong terminals - so a
                // PNP with its emitter on +5 V drove its collector to -2.4 V
                // instead of +2.4 V. Measured by
                // `a_pnp_conducts_from_its_emitter_not_into_its_collector`.
                let (ib, ic) = bjt_currents(v(e) - v(b), v(e) - v(c), beta, is_a);
                vec![(e, ib + ic), (b, -ib), (c, -ic)]
            }
            Element::MosfetN { d, g, s, k, vth_v, lambda } => {
                let id = mosfet_id(v(g) - v(s), v(d) - v(s), k, vth_v, lambda);
                vec![(d, id), (s, -id)]
            }
            Element::MosfetP { d, g, s, k, vth_v, lambda } => {
                let id = -mosfet_id(v(s) - v(g), v(s) - v(d), k, vth_v, lambda);
                vec![(d, id), (s, -id)]
            }
            _ => Vec::new(),
        }
    }

    fn is_nonlinear(e: &Element) -> bool {
        matches!(e, Element::Diode { .. } | Element::BjtNpn { .. } | Element::BjtPnp { .. } | Element::MosfetN { .. } | Element::MosfetP { .. })
    }

    /// The [`DeviceKind`] a hook is told about, or `None` for a linear device.
    fn device_kind(e: &Element) -> Option<DeviceKind> {
        match e {
            Element::Diode { .. } => Some(DeviceKind::Diode),
            Element::BjtNpn { .. } => Some(DeviceKind::BjtNpn),
            Element::BjtPnp { .. } => Some(DeviceKind::BjtPnp),
            Element::MosfetN { .. } => Some(DeviceKind::MosfetN),
            Element::MosfetP { .. } => Some(DeviceKind::MosfetP),
            _ => None,
        }
    }

    /// The device's terminals in the fixed order documented on
    /// [`crate::device_hook`]. A linear device has none.
    fn device_terminals(e: &Element) -> Vec<NodeId> {
        match *e {
            Element::Diode { a, b, .. } => vec![a, b],
            Element::BjtNpn { c, b, e: em, .. } | Element::BjtPnp { c, b, e: em, .. } => {
                vec![c, b, em]
            }
            Element::MosfetN { d, g, s, .. } | Element::MosfetP { d, g, s, .. } => vec![d, g, s],
            _ => Vec::new(),
        }
    }

    /// Terminal currents of a nonlinear device, with an optional
    /// [`DeviceStampHook`] replacing the built-in law.
    ///
    /// The returned list is what the Newton Jacobian and the AC small-signal both
    /// differentiate, so a hook that returns a different current law gets a
    /// correct Jacobian and a correct conductance for free. The hook is only
    /// consulted for a device [`Self::is_nonlinear`] calls nonlinear, and a
    /// hook that returns `None` currents keeps the built-in stamp exactly.
    fn device_currents(
        &self,
        element_index: usize,
        e: &Element,
        x: &[f64],
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<Vec<(NodeId, f64)>, CircuitError> {
        let builtin = self.device_currents_builtin(e, x);
        let (Some(hk), Some(kind)) = (hook, Self::device_kind(e)) else {
            return Ok(builtin);
        };
        let terminals = Self::device_terminals(e);
        let terminal_voltages: Vec<f64> =
            terminals.iter().map(|&nd| self.v_of(x, nd)).collect();
        let builtin_currents: Vec<f64> = terminals
            .iter()
            .map(|nd| {
                builtin
                    .iter()
                    .find(|(n, _)| n == nd)
                    .map(|(_, i)| *i)
                    .unwrap_or(0.0)
            })
            .collect();
        let edit = hk.device_currents(&DevicePoint {
            element_index,
            kind,
            terminals: &terminals,
            terminal_voltages: &terminal_voltages,
            builtin_currents_a: &builtin_currents,
        })?;
        let Some(currents) = edit.currents_a else {
            return Ok(builtin);
        };
        if currents.len() != terminals.len() {
            return Err(DeviceHookError::WrongLength {
                hook: hk.name().to_string(),
                got: currents.len(),
                want: terminals.len(),
            }
            .into());
        }
        let mut out = Vec::with_capacity(currents.len());
        for (k, value) in currents.into_iter().enumerate() {
            let finite = require_finite(hk.name(), "currents_a", value)?;
            out.push((terminals[k], finite));
        }
        Ok(out)
    }

    /// Assemble A x = z for one operating mode.
    /// mode: 0 = DC OP (C open, L short), 1 = transient step (dt, method),
    /// `guess` supplies nonlinear linearisation voltages.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        &self,
        x_guess: &[f64],
        mode: u8,
        dt: f64,
        method: Integration,
        t: f64,
        caps: &std::collections::HashMap<usize, CapState>,
        inds: &std::collections::HashMap<usize, (f64, f64)>,
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>), CircuitError> {
        let n = self.size();
        let mut am = vec![vec![0.0; n]; n];
        let mut z = vec![0.0; n];
        let branches = self.branch_elements();
        let branch_row = |elem_i: usize, circ: &Circuit| -> usize {
            let pos = branches.iter().position(|&x| x == elem_i).unwrap();
            circ.n_nodes - 1 + pos
        };
        let stamp_isrc = |z: &mut Vec<f64>, circ: &Circuit, into: NodeId, out_of: NodeId, amp: f64| {
            if let Some(i) = circ.idx(into) { z[i] += amp; }
            if let Some(j) = circ.idx(out_of) { z[j] -= amp; }
        };

        for (ei, e) in self.elements.iter().enumerate() {
            match *e {
                Element::Resistor { a, b, ohms } => {
                    // Validation guarantees `ohms > 0`, so this is a real
                    // conductance and not a floored one.
                    self.stamp_conductance(&mut am, a, b, 1.0 / ohms);
                }
                Element::CurrentSource { from, to, amps, ref wave, .. } => {
                    // Current flows from -> to through the source
                    // (enters node `to`, leaves node `from`).
                    stamp_isrc(&mut z, self, to, from, wave.value_at(amps, t)?);
                }
                Element::VoltageSource { a, b, dc_v, ref wave, .. } => {
                    let r = branch_row(ei, self);
                    let val = wave.value_at(dc_v, t)?;
                    if let Some(i) = self.idx(a) { am[i][r] += 1.0; am[r][i] += 1.0; }
                    if let Some(j) = self.idx(b) { am[j][r] -= 1.0; am[r][j] -= 1.0; }
                    z[r] = val;
                }
                Element::OpAmp { out, p, n, gain, vss, vdd } => {
                    let r = branch_row(ei, self);
                    let (a_eff, c_eff) = opamp_output_law(
                        self.v_of(x_guess, p),
                        self.v_of(x_guess, n),
                        gain,
                        vss,
                        vdd,
                    );
                    // Row: `v_out - a_eff*(vp - vn) = c_eff`. The `v_out`
                    // coefficient is what makes this a voltage-output device;
                    // it was missing, so the row enforced a virtual short and
                    // left the output node unconstrained by the amplifier.
                    if let Some(i) = self.idx(out) {
                        am[i][r] += 1.0;
                        am[r][i] += 1.0;
                    }
                    if let Some(j) = self.idx(p) { am[r][j] -= a_eff; }
                    if let Some(j) = self.idx(n) { am[r][j] += a_eff; }
                    z[r] = c_eff;
                }
                Element::Capacitor { a, b, farads } => {
                    if mode == 0 { continue; }
                    let st = caps.get(&ei).copied().unwrap_or(CapState { v_prev: 0.0, i_prev: 0.0 });
                    let (geq, inj) = match method {
                        Integration::BackwardEuler => {
                            let g = farads / dt;
                            (g, g * st.v_prev)
                        }
                        Integration::Trapezoidal => {
                            let g = 2.0 * farads / dt;
                            (g, g * st.v_prev + st.i_prev)
                        }
                    };
                    self.stamp_conductance(&mut am, a, b, geq);
                    stamp_isrc(&mut z, self, a, b, inj);
                }
                Element::Inductor { a, b, henrys } => {
                    let i_prev = inds.get(&ei).copied().unwrap_or((0.0, 0.0)).0;
                    if mode == 0 {
                        // Short circuit branch.
                        let r = branch_row(ei, self);
                        if let Some(i) = self.idx(a) { am[i][r] += 1.0; am[r][i] += 1.0; }
                        if let Some(j) = self.idx(b) { am[j][r] -= 1.0; am[r][j] -= 1.0; }
                        z[r] = 0.0;
                    } else {
                        // Companion model as Norton equivalent: current
                        // entering node a: i_n = G * (v_a - v_b) + I_hist,
                        // in parallel with the branch-current unknown.
                        // Branch row: v_a - v_b - R_eq * i_branch = -V_hist
                        // with R_eq = 1/G, V_hist = I_hist / G.
                        //   BE:  i_n = i_prev + (dt/L) v_n
                        //          => G = dt/L, I_hist = i_prev.
                        //   TRAP: i_n = i_prev + (dt/2L)(v_n + v_prev)
                        //          = i_prev + (dt/2L) v_prev + G v_n,
                        //          G = dt/(2L).
                        let r = branch_row(ei, self);
                        // inds: HashMap<usize,(i_prev, v_prev)> packed via
                        // the (f64,f64) value carried in ind_currents.
                        // Only the previous voltage is needed: the previous
                        // branch current is already bound as `i_prev` beside
                        // this match arm. A second binding of the same number
                        // then had to be discarded to keep the compiler quiet.
                        let v_p = inds.get(&ei).map(|s| s.1).unwrap_or(0.0);
                        let (geq, i_hist) = match method {
                            Integration::BackwardEuler => (dt / henrys, i_prev),
                            Integration::Trapezoidal => {
                                let g = dt / (2.0 * henrys);
                                (g, i_prev + g * v_p)
                            }
                        };
                        if let Some(i) = self.idx(a) { am[i][r] += 1.0; am[r][i] += 1.0; }
                        if let Some(j) = self.idx(b) { am[j][r] -= 1.0; am[r][j] -= 1.0; }
                        // `geq = dt/L` (BE) or `dt/(2L)` (trapezoidal), and both `dt`
                        // and `L` are validated positive by `assemble`, so `geq` is a
                        // real number. It used to be floored at `1e-300`: an underflowed
                        // conductance then became a finite 1e300 ohm companion instead of
                        // a non-finite matrix the solver would have refused.
                        am[r][r] = -1.0 / geq;
                        z[r] = -i_hist / geq;
                    }
                }
                Element::Mutual { .. } => {
                    // Stamped after the loop: a coupling needs the companion
                    // conductance of *both* inductors, and the second one may be
                    // later in the element list than this entry.
                }
                _ => {}
            }
        }

        // Mutual inductance in the transient companion model. An inductor's own
        // row is `v - i/geq = -i_hist/geq`, and coupling adds
        // `-(M/L)/geq * i_other` to that row with `+(M/L)/geq * i_other_prev`
        // moved to the right-hand side.
        //
        // DC is not touched: both branches are 0 V shorts there, so the
        // derivative terms carry no direct current and the coupling drops out.
        if mode != 0 {
            for e in &self.elements {
                let Element::Mutual {
                    first,
                    second,
                    henrys_m,
                    reverse_dot,
                } = *e
                else {
                    continue;
                };
                let sign = if reverse_dot { -1.0 } else { 1.0 };
                let row_of = |idx: usize| -> Option<(usize, f64, f64)> {
                    let Element::Inductor { henrys, .. } = self.elements[idx] else {
                        return None;
                    };
                    let geq = match method {
                        Integration::BackwardEuler => dt / henrys,
                        Integration::Trapezoidal => dt / (2.0 * henrys),
                    };
                    let i_prev = inds.get(&idx).copied().unwrap_or((0.0, 0.0)).0;
                    Some((branch_row(idx, self), henrys * geq, i_prev))
                };
                let (Some((r1, l_geq1, i1_prev)), Some((r2, l_geq2, i2_prev))) =
                    (row_of(first), row_of(second))
                else {
                    continue;
                };
                // k = M / (L * geq) is the coupling in the same units as the
                // branch current: M/dt for backward Euler, 2M/dt for
                // trapezoidal, because that inductor's own diag is scaled the
                // same way.
                let k1 = sign * henrys_m / l_geq1;
                let k2 = sign * henrys_m / l_geq2;
                am[r1][r2] -= k1;
                z[r1] -= k1 * i2_prev;
                am[r2][r1] -= k2;
                z[r2] -= k2 * i1_prev;
            }
        }

        // Nonlinear devices: numeric Jacobian linearisation at the guess.
        for (ei, e) in self.elements.iter().enumerate() {
            if !Self::is_nonlinear(e) { continue; }
            let base = self.device_currents(ei, e, x_guess, hook)?;
            // Which nodes appear: distinct terminal nodes of the device.
            let mut nodes: Vec<NodeId> = Vec::new();
            for &(nd, _) in &base { if !nodes.contains(&nd) { nodes.push(nd); } }
            // Perturb each relevant node voltage, recompute currents. The step is
            // relative to that node's own voltage (see `JACOBIAN_STEP_REL`): a fixed
            // microvolt is a good derivative on a 0.6 V junction and a
            // round-off-dominated subtraction on a 400 V collector.
            let mut jac: std::collections::HashMap<(NodeId, NodeId), f64> = Default::default();
            for &pn in &nodes {
                let eps =
                    JACOBIAN_STEP_REL * self.v_of(x_guess, pn).abs().max(JACOBIAN_VOLTAGE_SCALE_V);
                let mut xg = x_guess.to_vec();
                if let Some(i) = self.idx(pn) { if i < xg.len() { xg[i] += eps; } }
                let pert = self.device_currents(ei, e, &xg, hook)?;
                let base_map: std::collections::HashMap<NodeId, f64> = base.iter().copied().collect();
                for &(nd, i2) in &pert {
                    let i0 = base_map.get(&nd).copied().unwrap_or(0.0);
                    jac.insert((nd, pn), (i2 - i0) / eps);
                }
            }
            // KCL: sum of currents ENTERING device = -injection.
            // Linearised entering current I_k ≈ I_k0 + sum_j J_kj (v_j - v_j0).
            // Stamp conductance J (note sign) and injection.
            for &(nd, i0) in &base {
                // conductance terms: leaving-node current = -I_k.
                // A row nd gains +J_kj at column j (from -(-J v)) ... we
                // build A x = z with KCL sum(leaving) = sum(entering sources).
                // leaving = -I_k = -I_k0 - J (v - v0); move terms:
                // row: sum_j J_kj v_j on LHS with sign handled below.
                if let Some(i) = self.idx(nd) {
                    for &pn in &nodes {
                        let g = jac.get(&(nd, pn)).copied().unwrap_or(0.0);
                        if let Some(j) = self.idx(pn) {
                            am[i][j] += g;
                        }
                    }
                    // Constant: z += -(I_k0 - sum J_kj v_j0) ... derived:
                    // -I_k0 - J v + J v0 = 0 (device part of KCL) =>
                    // -J v (LHS) ... z contribution = I_k0 - J v0 with sign:
                    let mut lin = i0;
                    for &pn in &nodes {
                        let g = jac.get(&(nd, pn)).copied().unwrap_or(0.0);
                        lin -= g * self.v_of(x_guess, pn);
                    }
                    z[i] += -lin;
                }
            }
        }
        Ok((am, z))
    }

    #[allow(clippy::too_many_arguments)]
    fn newton_solve(
        &self,
        mode: u8,
        dt: f64,
        method: Integration,
        t: f64,
        caps: &std::collections::HashMap<usize, CapState>,
        inds: &std::collections::HashMap<usize, (f64, f64)>,
        guess: &[f64],
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<Vec<f64>, CircuitError> {
        let n = self.size();
        let mut x = guess.to_vec();
        x.resize(n, 0.0);
        let has_nl = self.elements.iter().any(Self::is_nonlinear)
            || self.elements.iter().any(|e| matches!(e, Element::OpAmp { .. }));
        let max_iter = if has_nl { 80 } else { 1 };
        for _ in 0..max_iter {
            let (a, z) = self.assemble(&x, mode, dt, method, t, caps, inds, hook)?;
            let xn = Self::solve_linear(&a, &z)?;
            let mut delta = 0.0_f64;
            for i in 0..n { delta = delta.max((xn[i] - x[i]).abs()); }
            if !has_nl { return Ok(xn); }
            // Damping guard against oscillation in stiff exponentials:
            // limit any node-voltage step to 1 V per iteration.
            let mut alpha = 1.0_f64;
            for i in 0..(self.n_nodes - 1).min(n) {
                let d = (xn[i] - x[i]).abs();
                if d > 1.0 { alpha = alpha.min(1.0 / d); }
            }
            if alpha < 1.0 { alpha *= 0.9; }
            for i in 0..n { x[i] += alpha * (xn[i] - x[i]); }
            if delta * alpha < 1e-10 { return Ok(x); }
        }
        Err(CircuitError::NoConverge("circuit".into()))
    }

    /// DC operating point (t = 0, capacitors open, inductors short).
    pub fn dc_operating_point(&self) -> Result<Vec<f64>, CircuitError> {
        self.dc_operating_point_with_hooks(None)
    }

    /// [`dc_operating_point`](Self::dc_operating_point) with an optional
    /// [`DeviceStampHook`] replacing one or more nonlinear devices' current law.
    ///
    /// The hook is differentiated numerically exactly as the built-in law is, so
    /// a mod's device gets a correct Newton Jacobian from one current law.
    pub fn dc_operating_point_with_hooks(
        &self,
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<Vec<f64>, CircuitError> {
        self.validate_elements()?;
        let caps: std::collections::HashMap<usize, CapState> = Default::default();
        let inds: std::collections::HashMap<usize, (f64, f64)> = Default::default();
        self.newton_solve(
            0,
            0.0,
            Integration::BackwardEuler,
            0.0,
            &caps,
            &inds,
            &vec![0.0; self.size()],
            hook,
        )
    }

    pub fn node_voltage(&self, x: &[f64], node: NodeId) -> f64 {
        self.v_of(x, node)
    }

    /// One transient step; returns the full unknown vector (node voltages
    /// first, then branch currents in element order).
    pub fn transient_step(
        &self,
        state: &mut TransientState,
        dt: f64,
        method: Integration,
    ) -> Result<Vec<f64>, CircuitError> {
        self.transient_step_with_hooks(state, dt, method, None)
    }

    /// [`transient_step`](Self::transient_step) with an optional
    /// [`DeviceStampHook`].
    ///
    /// The hook is consulted inside every Newton iteration of every step, so a
    /// mod's device law and its numerical Jacobian stay consistent through the
    /// whole transient.
    pub fn transient_step_with_hooks(
        &self,
        state: &mut TransientState,
        dt: f64,
        method: Integration,
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<Vec<f64>, CircuitError> {
        Self::check_step(dt)?;
        self.validate_elements()?;
        let t_next = state.t + dt;
        let guess = if state.last_solution.len() == self.size() {
            state.last_solution.clone()
        } else {
            vec![0.0; self.size()]
        };
        let x = self.newton_solve(
            1,
            dt,
            method,
            t_next,
            &state.cap_states,
            &state.ind_currents,
            &guess,
            hook,
        )?;
        // Update companion states.
        let branches = self.branch_elements();
        for (ei, e) in self.elements.iter().enumerate() {
            match *e {
                Element::Capacitor { a, b, farads } => {
                    let v = self.v_of(&x, a) - self.v_of(&x, b);
                    let st = state.cap_states.get(&ei).copied().unwrap_or(CapState { v_prev: 0.0, i_prev: 0.0 });
                    // Companion current for the next step:
                    //   BE:   i = C/dt (v - v_prev)
                    //   TRAP: i = 2C/dt (v - v_prev) - i_prev
                    let i_cap = match method {
                        Integration::BackwardEuler => farads / dt * (v - st.v_prev),
                        Integration::Trapezoidal => 2.0 * farads / dt * (v - st.v_prev) - st.i_prev,
                    };
                    state.cap_states.insert(ei, CapState { v_prev: v, i_prev: i_cap });
                }
                Element::Inductor { .. } => {
                    let pos = branches.iter().position(|&x| x == ei);
                    if let Some(p) = pos {
                        let i_val = x[self.n_nodes - 1 + p];
                        let v_val = if let Element::Inductor { a, b, .. } = *e { self.v_of(&x, a) - self.v_of(&x, b) } else { 0.0 };
                        state.ind_currents.insert(ei, (i_val, v_val));
                        state.ind_voltages.insert(ei, v_val);
                    }
                }
                _ => {}
            }
        }
        state.t = t_next;
        state.last_solution = x.clone();
        state.prev_next_v = t_next;
        let _ = state.prev_next_v;
        Ok(x)
    }

    pub fn run_transient(
        &self,
        duration_s: f64,
        dt_s: f64,
        method: Integration,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), CircuitError> {
        self.run_transient_with_hooks(duration_s, dt_s, method, None)
    }

    /// [`run_transient`](Self::run_transient) with an optional
    /// [`DeviceStampHook`].
    pub fn run_transient_with_hooks(
        &self,
        duration_s: f64,
        dt_s: f64,
        method: Integration,
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), CircuitError> {
        let mut state = TransientState::new();
        let steps = Self::check_transient_args(duration_s, dt_s)?;
        let mut times = Vec::with_capacity(steps + 1);
        let mut sols = Vec::with_capacity(steps + 1);
        times.push(0.0);
        sols.push(state.last_solution.clone().into_iter().chain(std::iter::repeat(0.0)).take(self.size()).collect::<Vec<f64>>());
        for _ in 0..steps {
            let x = self.transient_step_with_hooks(&mut state, dt_s, method, hook)?;
            times.push(state.t);
            sols.push(x);
        }
        Ok((times, sols))
    }

    /// Largest number of transient steps a single `run_transient` will attempt.
    ///
    /// A zero `dt` used to make `(duration / dt).ceil() as usize` saturate at
    /// `usize::MAX`, i.e. a loop that never ends. A grossly small step is the
    /// same bug in a milder form, so both are refused with the step count named.
    pub const MAX_TRANSIENT_STEPS: usize = 20_000_000;

    /// Checks a transient step size and duration before any integration.
    ///
    /// The companion models divide by `dt` (`i = C/dt (v - v_prev)`), so a zero
    /// or negative step does not merely lose accuracy: it produces an infinite
    /// or time-reversed circuit. The fix is named in the message.
    fn check_step(dt_s: f64) -> Result<(), CircuitError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(CircuitError::Invalid(format!(
                "time step dt_s must be a positive number of seconds (got {dt_s}); the companion models divide by dt"
            )));
        }
        Ok(())
    }

    fn check_transient_args(duration_s: f64, dt_s: f64) -> Result<usize, CircuitError> {
        Self::check_step(dt_s)?;
        if !duration_s.is_finite() || duration_s < 0.0 {
            return Err(CircuitError::Invalid(format!(
                "duration must be a finite, non-negative number of seconds (got {duration_s})"
            )));
        }
        let steps = (duration_s / dt_s).ceil();
        if !steps.is_finite() || steps > Self::MAX_TRANSIENT_STEPS as f64 {
            return Err(CircuitError::Invalid(format!(
                "duration {duration_s} s at dt {dt_s} s needs {steps} steps, over the {} step limit; use a larger dt or a shorter duration",
                Self::MAX_TRANSIENT_STEPS
            )));
        }
        Ok(steps as usize)
    }

    /// AC sweep at the given frequencies [Hz], linearising nonlinear
    /// devices at the DC operating point. Source AC magnitudes come from
    /// the element `ac_v`/`ac_a` fields. Returns per-frequency node
    /// voltages (complex, ground excluded: index node-1).
    pub fn ac_sweep(&self, freqs_hz: &[f64]) -> Result<Vec<Vec<(f64, f64)>>, CircuitError> {
        self.ac_sweep_with_hooks(freqs_hz, None)
    }

    /// [`ac_sweep`](Self::ac_sweep) with an optional [`DeviceStampHook`].
    ///
    /// The hook runs in the DC solve that sets the operating point and again in
    /// every small-signal linearisation, so a mod's device gets the conductance
    /// its own current law implies rather than the built-in one.
    pub fn ac_sweep_with_hooks(
        &self,
        freqs_hz: &[f64],
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<Vec<Vec<(f64, f64)>>, CircuitError> {
        self.validate_elements()?;
        for &f in freqs_hz {
            if !f.is_finite() || f < 0.0 {
                return Err(CircuitError::Invalid(format!(
   "AC sweep frequency must be a finite, non-negative number of hertz, got {f}"
                )));
            }
        }
        let xop = self.dc_operating_point_with_hooks(hook)?;
        let mut out = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            let w = 2.0 * std::f64::consts::PI * f;
            let sol = self.ac_solve_at(w, &xop, hook)?;
            out.push(sol);
        }
        Ok(out)
    }

    #[allow(clippy::needless_range_loop)]
    fn ac_solve_at(
        &self,
        omega: f64,
        xop: &[f64],
        hook: Option<&dyn DeviceStampHook>,
    ) -> Result<Vec<(f64, f64)>, CircuitError> {
        let nn = self.n_nodes - 1;
        let branches = self.branch_elements();
        let m = nn + branches.len();
        let mut am: Vec<Vec<(f64, f64)>> = vec![vec![(0.0, 0.0); m]; m];
        let mut z: Vec<(f64, f64)> = vec![(0.0, 0.0); m];
        let brow = |ei: usize, branches: &Vec<usize>, nn: usize| -> usize {
            nn + branches.iter().position(|&x| x == ei).unwrap()
        };
        for (ei, e) in self.elements.iter().enumerate() {
            match *e {
                Element::Resistor { a: na, b: nb, ohms } => {
                    let g = 1.0 / ohms;
                    stamp_g_ac(&mut am, self, na, nb, (g, 0.0));
                }
                Element::Capacitor { a: na, b: nb, farads } => {
                    stamp_g_ac(&mut am, self, na, nb, (0.0, omega * farads));
                }
                Element::Inductor { a: na, b: nb, henrys } => {
                    let r = brow(ei, &branches, nn);
                    if let Some(i) = self.idx(na) { am[i][r].0 += 1.0; am[r][i].0 += 1.0; }
                    if let Some(j) = self.idx(nb) { am[j][r].0 -= 1.0; am[r][j].0 -= 1.0; }
                    am[r][r] = (0.0, -omega * henrys);
                }
                Element::Mutual {
                    first,
                    second,
                    henrys_m,
                    reverse_dot,
                } => {
                    // v1 = jw L1 i1 + jw M i2, so each inductor's own branch row
                    // gains an off-diagonal jw M at the other branch's column.
                    // The sign is the dot convention: the reference direction
                    // enters node `a`, so the coupling is positive when both
                    // `a` nodes are dotted.
                    let r1 = brow(first, &branches, nn);
                    let r2 = brow(second, &branches, nn);
                    let sign = if reverse_dot { -1.0 } else { 1.0 };
                    let jw_m = (0.0, -sign * omega * henrys_m);
                    am[r1][r2] = (am[r1][r2].0 + jw_m.0, am[r1][r2].1 + jw_m.1);
                    am[r2][r1] = (am[r2][r1].0 + jw_m.0, am[r2][r1].1 + jw_m.1);
                }
                Element::VoltageSource { a: na, b: nb, ac_v, .. } => {
                    let r = brow(ei, &branches, nn);
                    if let Some(i) = self.idx(na) { am[i][r].0 += 1.0; am[r][i].0 += 1.0; }
                    if let Some(j) = self.idx(nb) { am[j][r].0 -= 1.0; am[r][j].0 -= 1.0; }
                    z[r] = (ac_v, 0.0);
                }
                Element::CurrentSource { from, to, ac_a, .. } => {
                    if let Some(i) = self.idx(to) { z[i].0 += ac_a; }
                    if let Some(j) = self.idx(from) { z[j].0 -= ac_a; }
                }
                Element::OpAmp { out, p, n: nnode, gain, vss, vdd } => {
                    let r = brow(ei, &branches, nn);
                    // The small-signal gain is the derivative of the same
                    // output law: `gain` in the linear band, **zero** when the
                    // amplifier is on a rail. An AC sweep used to be taken
                    // through the infinite-gain virtual short whatever the DC
                    // operating point was, so a saturated stage still showed a
                    // closed-loop gain it could not deliver.
                    let (a_eff, _) = opamp_output_law(
                        self.v_of(xop, p),
                        self.v_of(xop, nnode),
                        gain,
                        vss,
                        vdd,
                    );
                    if let Some(i) = self.idx(out) {
                        am[i][r].0 += 1.0;
                        am[r][i].0 += 1.0;
                    }
                    if let Some(j) = self.idx(p) { am[r][j].0 -= a_eff; }
                    if let Some(j) = self.idx(nnode) { am[r][j].0 += a_eff; }
                }
                Element::Diode { .. } | Element::BjtNpn { .. } | Element::BjtPnp { .. } | Element::MosfetN { .. } | Element::MosfetP { .. } => {
                    let base = self.device_currents(ei, e, xop, hook)?;
                    let mut nodes: Vec<NodeId> = Vec::new();
                    for &(nd, _) in &base { if !nodes.contains(&nd) { nodes.push(nd); } }
                    for &pn in &nodes {
                        // Same relative step as the Newton Jacobian: the AC
                        // small-signal conductances are the derivative of the same
                        // device currents at the same operating point, so they must
                        // not be a different difference quotient.
                        let eps = JACOBIAN_STEP_REL
                            * self.v_of(xop, pn).abs().max(JACOBIAN_VOLTAGE_SCALE_V);
                        let mut xg = xop.to_vec();
                        if let Some(i) = self.idx(pn) { if i < xg.len() { xg[i] += eps; } }
                        let pert = self.device_currents(ei, e, &xg, hook)?;
                        let base_map: std::collections::HashMap<NodeId, f64> = base.iter().copied().collect();
                        for &(nd, i2) in &pert {
                            let g = (i2 - base_map.get(&nd).copied().unwrap_or(0.0)) / eps;
                            if let Some(i) = self.idx(nd) {
                                if let Some(j) = self.idx(pn) { am[i][j].0 += g; }
                            }
                        }
                    }
                }
            }
        }
        let mut aug: Vec<Vec<(f64, f64)>> = am.iter().enumerate().map(|(i, row)| {
            let mut r = row.clone();
            r.push(z[i]);
            r
        }).collect();
        for col in 0..m {
            let mut piv = col;
            let mut best = aug[col][col].0.hypot(aug[col][col].1);
            for r in (col + 1)..m {
                let m2 = aug[r][col].0.hypot(aug[r][col].1);
                if m2 > best { best = m2; piv = r; }
            }
            if best < 1e-14 { return Err(CircuitError::Singular(format!("ac column {col}"))); }
            if piv != col { aug.swap(piv, col); }
            for r in (col + 1)..m {
                let f = cdiv(aug[r][col], aug[col][col]);
                if f.0 != 0.0 || f.1 != 0.0 {
                    for c in col..=m {
                        let prod = (f.0 * aug[col][c].0 - f.1 * aug[col][c].1, f.0 * aug[col][c].1 + f.1 * aug[col][c].0);
                        aug[r][c] = (aug[r][c].0 - prod.0, aug[r][c].1 - prod.1);
                    }
                }
            }
        }
        let mut x = vec![(0.0, 0.0); m];
        for i in (0..m).rev() {
            let mut s = aug[i][m];
            for c in (i + 1)..m {
                let prod = (aug[i][c].0 * x[c].0 - aug[i][c].1 * x[c].1, aug[i][c].0 * x[c].1 + aug[i][c].1 * x[c].0);
                s = (s.0 - prod.0, s.1 - prod.1);
            }
            x[i] = cdiv(s, aug[i][i]);
        }
        Ok(x[..nn].to_vec())
    }
}

fn stamp_g_ac(am: &mut [Vec<(f64, f64)>], circ: &Circuit, na: NodeId, nb: NodeId, g: (f64, f64)) {
    if let Some(i) = circ.idx(na) {
        if let Some(j) = circ.idx(nb) { let t = am[i][j]; am[i][j] = (t.0 - g.0, t.1 - g.1); }
        let t = am[i][i]; am[i][i] = (t.0 + g.0, t.1 + g.1);
    }
    if let Some(j) = circ.idx(nb) {
        if let Some(i) = circ.idx(na) { let t = am[j][i]; am[j][i] = (t.0 - g.0, t.1 - g.1); }
        let t = am[j][j]; am[j][j] = (t.0 + g.0, t.1 + g.1);
    }
}

fn cdiv(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

/// BJT forward-active magnitudes, `(Ib, Ic)`, as positive numbers.
///
/// `vbe_fwd` / `vce_fwd` are the **junction-forward** pair for whichever
/// polarity is being modelled: `vbe`, `vce` for an NPN and `veb`, `vec` for a
/// PNP. The function takes no polarity argument on purpose - the polarity lives
/// in the caller's stamp, where it decides which terminal carries which
/// current. It used to take a `sign` that was immediately discarded
/// (`let _ = sign;`), and the PNP call site then stamped the NPN pattern: a dead
/// parameter hiding a live bug.
///
/// Exponential Ebers-Moll core with a smooth saturation factor
/// `Ic *= (1 - exp(-Vce/Vt))` for `Vce > 0`, so `Ic -> 0` at `Vce = 0`.
/// Reverse active and the base-collector diode are not modelled; this is a
/// level-1 core.
fn bjt_currents(vbe_fwd: f64, vce_fwd: f64, beta: f64, is_a: f64) -> (f64, f64) {
    let ib = is_a * ((vbe_fwd / VT).exp().min(1e30) - 1.0);
    let mut ic = beta * ib;
    if vce_fwd > 0.0 {
        ic *= 1.0 - (-vce_fwd / VT).exp();
    } else {
        ic = 0.0; // reverse active neglected in this level model
    }
    (ib, ic)
}

/// Shichman-Hodges level-1 drain current (with channel-length modulation).
fn mosfet_id(vgs: f64, vds: f64, k: f64, vth: f64, lambda: f64) -> f64 {
    let vov = vgs - vth;
    if vov <= 0.0 || vds <= 0.0 {
        // Triode with negative vds handled by symmetry in caller for PMOS.
        if vds < 0.0 && vov > 0.0 {
            // reverse triode
            return -mosfet_id(vgs - vds, -vds, k, vth, lambda);
        }
        return 0.0;
    }
    if vds < vov {
        k * (2.0 * vov * vds - vds * vds) * (1.0 + lambda * vds)
    } else {
        k * vov * vov * (1.0 + lambda * vds)
    }
}

/// The op-amp output law, written as the linear row it becomes at a guess or
/// an operating point: `v_out = a_eff * (vp - vn) + c_eff`.
///
/// The device's output is a hard clamp of `gain * (vp - vn)` to `[vss, vdd]`,
/// which is piecewise linear. Inside the band the row is
/// `v_out - gain*(vp - vn) = 0` (finite gain), and outside it the row is
/// `v_out = rail` with **no** dependence on the inputs, because a saturated
/// amplifier's output does not follow its inputs any more.
///
/// This replaces a row that was neither. The old row carried `gain*(vp - vn)`
/// and `clamp(...)` on the right-hand side but **no `v_out` coefficient**, so
/// the equation it actually enforced was `vp = vn`: a nullor with an
/// infinite-gain virtual short. The clamp was divided by `gain` on the way
/// through, so it never engaged, and an op-amp asking for 20 V from a +-15 V
/// supply returned 20 V with its feedback node still tracking the input --
/// exactly the two things a saturated amplifier cannot do. Measured by
/// `an_opamp_that_cannot_reach_its_target_sits_on_its_rail`.
///
/// `vss` / `vdd` are the **saturation limits** (where the output stops), not
/// the supply pin voltages; a real rail-to-rail part stops a little inside its
/// rails, and a caller who cares states that limit here.
fn opamp_output_law(vp: f64, vn: f64, gain: f64, vss: f64, vdd: f64) -> (f64, f64) {
    let lin = gain * (vp - vn);
    if lin >= vdd {
        (0.0, vdd)
    } else if lin <= vss {
        (0.0, vss)
    } else {
        (gain, 0.0)
    }
}

// ---------------------------------------------------------------------------
// Digital event-driven logic with propagation delay.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateKind { Not, And, Or, Nand, Nor, Xor, Buffer }

#[derive(Debug, Clone)]
pub struct Gate {
    pub name: String,
    pub kind: GateKind,
    pub inputs: Vec<String>,
    pub output: String,
    pub delay_s: f64,
}

#[derive(Clone)]
struct Event {
    time: f64,
    seq: u64,
    signal: String,
    value: bool,
}

impl PartialEq for Event { fn eq(&self, o: &Self) -> bool { self.time == o.time && self.seq == o.seq } }
impl Eq for Event {}
impl PartialOrd for Event { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Event {
    /// Total order on `(time desc, seq desc)`.
    ///
    /// `total_cmp` rather than `partial_cmp(..).unwrap_or(Equal)`: a heap's
    /// ordering must be total, and a NaN time compared equal to every other time
    /// breaks the invariant, so events could pop out of order. `DigitalCircuit::validate`
    /// refuses a non-finite delay, so a NaN cannot get here from a validated
    /// circuit; the order still does not depend on it.
    fn cmp(&self, o: &Self) -> Ordering {
        o.time.total_cmp(&self.time).then(o.seq.cmp(&self.seq))
    }
}

pub struct DigitalCircuit {
    pub gates: Vec<Gate>,
    values: std::collections::HashMap<String, bool>,
    pending: BinaryHeap<Event>,
    seq: u64,
    pub v_high: f64,
    pub v_low: f64,
    /// Set when the last schedule stopped at `MAX_PROPAGATION_PASSES` instead of
    /// settling. A delay-free loop schedules a new event on every pass, so the
    /// cap is needed; but a netlist that stops there is not in a solution of
    /// anything, and saying so is better than returning whatever it reached.
    last_schedule_truncated: bool,
}

/// One row of a truth table: `(input values, output values)`, each in the order
/// the caller listed the nets.
pub type TruthRow = (Vec<bool>, Vec<bool>);

/// Combinational truth of one gate for an already-read input vector.
///
/// Shared by the event path and the truth-table path so the two can never
/// disagree about what a gate means.
fn eval_gate_values(kind: &GateKind, ins: &[bool]) -> bool {
    match kind {
        GateKind::Not => !ins.first().copied().unwrap_or(false),
        GateKind::Buffer => ins.first().copied().unwrap_or(false),
        GateKind::And => ins.iter().all(|&x| x),
        GateKind::Or => ins.iter().any(|&x| x),
        GateKind::Nand => !ins.iter().all(|&x| x),
        GateKind::Nor => !ins.iter().any(|&x| x),
        GateKind::Xor => ins.iter().fold(false, |a, &x| a ^ x),
    }
}

impl DigitalCircuit {
    /// Passes `propagate` will make before it gives up on settling.
    pub const MAX_PROPAGATION_PASSES: usize = 1000;

    /// Events one `update_to` call will apply before it gives up.
    pub const MAX_EVENTS_PER_UPDATE: usize = 1_000_000;

    pub fn new(v_high: f64, v_low: f64) -> Self {
        Self {
            gates: Vec::new(),
            values: Default::default(),
            pending: Default::default(),
            seq: 0,
            v_high,
            v_low,
            last_schedule_truncated: false,
        }
    }
    pub fn add_gate(&mut self, g: Gate) {
        self.values.entry(g.output.clone()).or_insert(false);
        self.gates.push(g);
    }
    /// Drives an external input pin, adding the net if the netlist has not
    /// seen it yet. A gate that reads a name nobody drives is refused by
    /// [`DigitalCircuit::validate`], so a misspelled pin is caught there.
    pub fn set_input(&mut self, name: &str, value: bool, t: f64) {
        self.values.insert(name.to_string(), value);
        self.last_schedule_truncated = self.propagate(name, t);
    }

    /// Whether the last `set_input`/`update_to` hit a scheduling cap, so the
    /// state it left is not a settled solution.
    pub fn schedule_was_truncated(&self) -> bool {
        self.last_schedule_truncated
    }
    /// Level of a net, refusing a name the netlist does not carry.
    ///
    /// This used to return `false` for an unknown name, so a misspelled net
    /// read exactly like a low one — `circuit.get("outp")` reported logic 0
    /// for a net that does not exist. `validate` cannot catch that read because
    /// it happens outside the netlist.
    pub fn get(&self, name: &str) -> Result<bool, CircuitError> {
        self.values
            .get(name)
            .copied()
            .ok_or_else(|| CircuitError::UnknownNet {
                name: name.to_string(),
                known: self.known_nets().join(", "),
            })
    }

    /// Every net the netlist carries: gate inputs and gate outputs, sorted.
    pub fn known_nets(&self) -> Vec<String> {
        let mut nets: Vec<String> = self.gates.iter().flat_map(|g| g.inputs.iter().cloned()).collect();
        nets.extend(self.values.keys().cloned());
        nets.sort();
        nets.dedup();
        nets
    }

    /// Level inside the solver, where a name is known to exist.
    fn level(&self, name: &str) -> bool {
        self.values.get(name).copied().unwrap_or(false)
    }

    /// The pin voltage of a net, refusing a name the netlist does not carry.
    pub fn voltage_of(&self, name: &str) -> Result<f64, CircuitError> {
        Ok(if self.get(name)? { self.v_high } else { self.v_low })
    }

    fn eval_gate(&self, g: &Gate) -> bool {
        let ins: Vec<bool> = g.inputs.iter().map(|n| self.level(n)).collect();
        eval_gate_values(&g.kind, &ins)
    }
    /// Schedules the downstream events for a change, in insertion order.
    ///
    /// Returns `true` when it stopped at the pass cap rather than settling.
    /// A combinational loop (`y = !y`) has no fixed point, so the previous
    /// `guard < 1000` silently left the netlist somewhere in the middle of an
    /// oscillation; the return value lets the caller say so.
    fn propagate(&mut self, _changed: &str, t: f64) -> bool {
        let mut any = true;
        let mut guard = 0;
        while any && guard < Self::MAX_PROPAGATION_PASSES {
            any = false;
            guard += 1;
            let gates = self.gates.clone();
            for g in &gates {
                let want = self.eval_gate(g);
                // Account for already-pending event for this output.
                let scheduled = self.pending.iter()
                    .filter(|e| e.signal == g.output)
                    .max_by(|a, b| a.time.total_cmp(&b.time))
                    .map(|e| e.value);
                let effective = scheduled.unwrap_or_else(|| self.level(&g.output));
                if want != effective {
                    self.seq += 1;
                    self.pending.push(Event { time: t + g.delay_s, seq: self.seq, signal: g.output.clone(), value: want });
                    any = true;
                }
            }
        }
        any
    }
    /// Apply all events with time <= t_end; returns applied (time, signal, value).
    pub fn update_to(&mut self, t_end: f64) -> Vec<(f64, String, bool)> {
        let mut applied = Vec::new();
        while let Some(ev) = self.pending.peek() {
            if ev.time > t_end { break; }
            if applied.len() >= Self::MAX_EVENTS_PER_UPDATE {
                // A zero-delay loop re-schedules at the same instant forever;
                // stop and report instead of spinning.
                self.last_schedule_truncated = true;
                break;
            }
            let ev = self.pending.pop().unwrap();
            self.values.insert(ev.signal.clone(), ev.value);
            applied.push((ev.time, ev.signal.clone(), ev.value));
            // Re-propagate downstream at the event time.
            if self.propagate(&ev.signal, ev.time) {
                self.last_schedule_truncated = true;
            }
        }
        applied
    }
    /// Checks the netlist before it is simulated.
    ///
    /// Three things used to be swallowed: a gate input that nothing drives read
    /// as logic 0 (a typo produced a plausible, wrong circuit), two gates could
    /// drive the same net (last write won), and a negative propagation delay was
    /// never looked at. `primary_inputs` names the signals the caller drives
    /// from outside, so a net must be either one of those or another gate's
    /// output.
    pub fn validate_with_inputs(&self, primary_inputs: &[&str]) -> Result<(), CircuitError> {
        let mut driver: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
        for g in &self.gates {
            if !g.delay_s.is_finite() || g.delay_s < 0.0 {
                return Err(CircuitError::Invalid(format!(
                    "gate '{}' has propagation delay {} s; it must be a finite, non-negative number",
                    g.name, g.delay_s
                )));
            }
            if let Some(prev) = driver.insert(g.output.as_str(), g.name.as_str()) {
                return Err(CircuitError::Invalid(format!(
                    "gates '{prev}' and '{}' both drive net '{}'; a net takes exactly one driver",
                    g.name, g.output
                )));
            }
        }
        for g in &self.gates {
            let arity_ok = match g.kind {
                GateKind::Not | GateKind::Buffer => g.inputs.len() == 1,
                _ => g.inputs.len() >= 2,
            };
            if !arity_ok {
                return Err(CircuitError::Invalid(format!(
                    "gate '{}' ({:?}) takes {} input(s); a NOT/BUFFER takes one and AND/OR/NAND/NOR/XOR take at least two",
                    g.name,
                    g.kind,
                    g.inputs.len()
                )));
            }
            for inp in &g.inputs {
                let known = driver.contains_key(inp.as_str())
                    || primary_inputs.iter().any(|p| *p == inp)
                    || self.values.contains_key(inp.as_str());
                if !known {
                    return Err(CircuitError::Invalid(format!(
                        "gate '{}' reads net '{}', which no gate drives and no input sets; check the name",
                        g.name, inp
                    )));
                }
            }
        }

        // A feedback loop with no delay anywhere inside it is an
        // infinite-frequency oscillator. The event loop cannot resolve it, and
        // the state it happens to land on is arbitrary and self-inconsistent
        // (`a = !b` while `a` reads false and `b` reads true), so refuse the
        // netlist instead of simulating it. A loop *with* delay is a real ring
        // oscillator and passes.
        let mut reads_net: std::collections::HashMap<&str, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, g) in self.gates.iter().enumerate() {
            for inp in &g.inputs {
                reads_net.entry(inp.as_str()).or_default().push(i);
            }
        }
        for (start, first) in self.gates.iter().enumerate() {
            let mut stack: Vec<(usize, f64)> = reads_net
                .get(first.output.as_str())
                .map(|v| {
                    v.iter()
                        .map(|&i| (i, first.delay_s + self.gates[i].delay_s))
                        .collect()
                })
                .unwrap_or_default();
            let mut seen: std::collections::HashSet<(usize, u64)> = std::collections::HashSet::new();
            while let Some((gi, loop_delay)) = stack.pop() {
                if gi == start {
                    if loop_delay <= 0.0 {
                        return Err(CircuitError::Invalid(format!(
                            "net '{}' feeds back into gate '{}' with no delay anywhere in the loop; \
                             a delay-free loop has no stable value, so give at least one gate in the loop a propagation delay",
                            first.output, first.name
                        )));
                    }
                    continue;
                }
                if !seen.insert((gi, loop_delay.to_bits())) {
                    continue;
                }
                let g = &self.gates[gi];
                if let Some(next) = reads_net.get(g.output.as_str()) {
                    for &ni in next {
                        stack.push((ni, loop_delay + self.gates[ni].delay_s));
                    }
                }
            }
        }
        Ok(())
    }

    /// `validate_with_inputs` against the nets already introduced by
    /// `set_input`.
    pub fn validate(&self) -> Result<(), CircuitError> {
        self.validate_with_inputs(&[])
    }

    /// Truth table over the listed primary inputs (in order), outputs evaluated
    /// after settling (delays ignored). Returns rows of (inputs, outputs).
    ///
    /// Refuses instead of guessing: a netlist with a delay-free loop has no
    /// settled state (an oscillator is not a truth table), and a misspelled
    /// output name used to come back as a column of `false`.
    pub fn truth_table(
        &self,
        inputs: &[&str],
        outputs: &[&str],
    ) -> Result<Vec<TruthRow>, CircuitError> {
        self.validate_with_inputs(inputs)?;
        if inputs.len() > 20 {
            return Err(CircuitError::Invalid(format!(
                "a truth table over {} inputs is 2^{} rows; 20 inputs is the limit",
                inputs.len(),
                inputs.len()
            )));
        }
        let drivers: std::collections::HashSet<&str> =
            self.gates.iter().map(|g| g.output.as_str()).collect();
        for out in outputs {
            if !drivers.contains(*out) && !inputs.contains(out) {
                return Err(CircuitError::Invalid(format!(
                    "truth table asks for net '{out}', which no gate drives and which is not one of the listed inputs"
                )));
            }
        }

        let max_passes = self.gates.len() * 4 + 32;
        let mut rows = Vec::new();
        let n = inputs.len();
        for combo in 0..(1usize << n) {
            let mut vals: std::collections::HashMap<String, bool> = self.values.clone();
            for (i, name) in inputs.iter().enumerate() {
                vals.insert((*name).to_string(), (combo >> (n - 1 - i)) & 1 == 1);
            }
            let mut settled = false;
            for _ in 0..max_passes {
                let mut changed = false;
                for g in &self.gates {
                    let get = |nm: &str| vals.get(nm).copied().unwrap_or(false);
                    let ins: Vec<bool> = g.inputs.iter().map(|x| get(x)).collect();
                    let v = eval_gate_values(&g.kind, &ins);
                    if vals.get(&g.output).copied() != Some(v) {
                        vals.insert(g.output.clone(), v);
                        changed = true;
                    }
                }
                if !changed {
                    settled = true;
                    break;
                }
            }
            if !settled {
                return Err(CircuitError::Invalid(format!(
                    "the netlist did not settle after {max_passes} passes (row {combo} of {n} inputs); a delay-free loop has no truth table, so give the gates a delay and use set_input/update_to"
                )));
            }
            rows.push((
                inputs.iter().map(|x| vals.get(*x).copied().unwrap_or(false)).collect(),
                outputs.iter().map(|x| vals.get(*x).copied().unwrap_or(false)).collect(),
            ));
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------------
// Brushed DC motor electrical + mechanical model (coupled demo).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MotorModel {
    pub resistance_ohm: f64,
    pub inductance_h: f64,
    pub ke_v_per_rad_s: f64,
    pub kt_n_m_per_a: f64,
    pub inertia_kg_m2: f64,
    pub viscous_n_m_s: f64,
    pub coulomb_n_m: f64,
    /// Thrust coefficient: T = ct * omega^2 [N].
    pub thrust_ct: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct MotorState {
    pub current_a: f64,
    pub omega_rad_s: f64,
}

impl MotorModel {
    pub fn new() -> Self {
        Self {
            resistance_ohm: 0.35,
            inductance_h: 0.0004,
            ke_v_per_rad_s: 0.02,
            kt_n_m_per_a: 0.02,
            inertia_kg_m2: 0.00008,
            viscous_n_m_s: 0.0002,
            coulomb_n_m: 0.002,
            thrust_ct: 2.0e-6,
        }
    }
    /// Every parameter the mechanical and electrical terms divide by, checked
    /// once.
    ///
    /// The update used to divide by `inductance_h.max(1e-12)` and
    /// `inertia_kg_m2.max(1e-15)`, so a motor described with zero inductance ran
    /// as an infinite-current machine and reported a finite number. A non-finite
    /// or non-positive parameter is refused here instead.
    pub fn validate(&self) -> Result<(), CircuitError> {
        let positive = [
  ("resistance_ohm", self.resistance_ohm),
  ("inductance_h", self.inductance_h),
  ("ke_v_per_rad_s", self.ke_v_per_rad_s),
  ("kt_n_m_per_a", self.kt_n_m_per_a),
  ("inertia_kg_m2", self.inertia_kg_m2),
        ];
        for (field, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(CircuitError::InvalidModel(format!(
   "MotorModel.{field} must be finite and positive, got {value}; \
  it is divided by every step, so a zero would be an infinite term"
                )));
            }
        }
        for (field, value) in [
  ("viscous_n_m_s", self.viscous_n_m_s),
  ("coulomb_n_m", self.coulomb_n_m),
  ("thrust_ct", self.thrust_ct),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(CircuitError::InvalidModel(format!(
   "MotorModel.{field} must be finite and non-negative, got {value}"
                )));
            }
        }
        Ok(())
    }

    /// Advance the motor one explicit step.
    ///
    /// `load_torque_n_m` is a **magnitude** that always opposes rotation (a
    /// propeller or a brake). It is refused if negative: taking `abs()` of it
    /// would silently turn a mis-signed driving torque into a load, and this
    /// model has no signed shaft-torque input yet.
    ///
    /// Coulomb friction is applied as a *resistive* torque that can stop the
    /// shaft but cannot reverse it. The old code integrated every torque term
    /// and then ran `if omega < 0 { omega = 0 }`, which had two faults: it
    /// truncated a genuinely back-driven motor (a negative supply voltage drove
    /// the shaft backwards, where it was clipped and reported as stalled), and
    /// it let friction and the load together build a negative speed that the
    /// clip then erased, hiding an unstable step size.
    pub fn step(
        &self,
        s: &mut MotorState,
        voltage_v: f64,
        load_torque_n_m: f64,
        dt_s: f64,
    ) -> Result<(), CircuitError> {
        self.validate()?;
        if !voltage_v.is_finite() {
            return Err(CircuitError::InvalidModel(format!(
   "voltage_v must be finite, got {voltage_v}"
            )));
        }
        if !(load_torque_n_m.is_finite() && load_torque_n_m >= 0.0) {
            return Err(CircuitError::InvalidModel(format!(
   "load_torque_n_m must be finite and non-negative (it is a magnitude \
  that opposes rotation), got {load_torque_n_m}"
            )));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(CircuitError::InvalidModel(format!(
   "dt_s must be finite and positive, got {dt_s}"
            )));
        }

        // Electrical: L di/dt = V - R i - ke omega, explicit.
        let back_emf = self.ke_v_per_rad_s * s.omega_rad_s;
        let di_dt = (voltage_v - self.resistance_ohm * s.current_a - back_emf) / self.inductance_h;
        s.current_a += di_dt * dt_s;

        // Mechanical: the shaft would reach this speed with the electromagnetic
        // torque and viscous drag alone (viscous drag is proportional to speed,
        // so it vanishes as the shaft stops and cannot reverse it).
        let t_em = self.kt_n_m_per_a * s.current_a;
        let w_free = s.omega_rad_s
            + (t_em - self.viscous_n_m_s * s.omega_rad_s) * dt_s / self.inertia_kg_m2;

        // Coulomb friction and the external load are bounded and purely
        // resistive: they can remove at most `(c + load) * dt / J` of speed this
        // step. If that is enough to carry the shaft through zero, it sticks;
        // otherwise the speed keeps the sign the drive gave it.
        let resistive_n_m = self.coulomb_n_m + load_torque_n_m;
        let stick_band = resistive_n_m * dt_s / self.inertia_kg_m2;
        s.omega_rad_s = if w_free.abs() <= stick_band {
            0.0
        } else {
            w_free - stick_band * w_free.signum()
        };
        Ok(())
    }

    /// Signed thrust [N]: a propeller turning backwards pushes backwards.
    ///
    /// The old form returned `ct * omega^2`, a non-negative number, so a reversing
    /// rotor looked like it produced forward thrust.
    pub fn thrust_n(&self, s: &MotorState) -> f64 {
        self.thrust_ct * s.omega_rad_s * s.omega_rad_s.abs()
    }

    /// Steady-state speed (no load) from the analytic balance
    /// V = R*I + ke*w, kt*I = b*w + c*sign(w).
    ///
    /// Signed: a reversed supply gives a reversed speed. The old form ended in
    /// `.max(0.0)`, so `steady_speed(-12.0)` reported `0.0` and a check against it
    /// could never see a reversing drive.
    pub fn steady_speed(&self, voltage_v: f64) -> Result<f64, CircuitError> {
        self.validate()?;
        if !voltage_v.is_finite() {
            return Err(CircuitError::InvalidModel(format!(
   "voltage_v must be finite, got {voltage_v}"
            )));
        }
        // I = (b w + c)/kt ; V = R I + ke w
        let num = voltage_v - self.resistance_ohm * self.coulomb_n_m / self.kt_n_m_per_a;
        let den = self.ke_v_per_rad_s
            + self.resistance_ohm * self.viscous_n_m_s / self.kt_n_m_per_a;
        Ok(num / den)
    }
}

impl Default for MotorModel {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rc_circuit() -> Circuit {
        // Node 1 = source/RC junction input (5 V), node 2 = cap node.
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 5.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 1, b: 2, ohms: 1000.0 });
        c.add(Element::Capacitor { a: 2, b: GND, farads: 1e-6 });
        c
    }

    #[test]
    fn a_zero_or_negative_time_step_is_refused_by_name() {
        let c = rc_circuit();
        let mut state = TransientState::new();
        // The companion models divide by dt, so a zero step used to produce an
        // infinite companion current and a non-finite solution.
        let err = c
            .transient_step(&mut state, 0.0, Integration::BackwardEuler)
            .expect_err("a zero step must be refused");
        assert!(err.to_string().contains("dt_s"), "{err}");
        let err = c
            .transient_step(&mut state, -1.0e-9, Integration::BackwardEuler)
            .expect_err("a negative step must be refused");
        assert!(err.to_string().contains("dt_s"), "{err}");
        // And the whole run refuses before looping: `duration / 0` used to
        // saturate at usize::MAX and hang.
        assert!(c.run_transient(1.0, 0.0, Integration::Trapezoidal).is_err());
        assert!(c
            .run_transient(f64::NAN, 1.0e-6, Integration::Trapezoidal)
            .is_err());
    }

    #[test]
    fn an_absurd_step_count_is_refused_with_the_numbers() {
        let c = rc_circuit();
        // One second of one-nanosecond steps is 1e9 steps: 50x the documented
        // 2e7 limit. (1e-3 s at 1e-9 s would only be 1e6 and is legal.)
        let err = c
            .run_transient(1.0, 1.0e-9, Integration::BackwardEuler)
            .expect_err("an absurd step count must be refused");
        let msg = err.to_string();
        assert!(msg.contains("1000000000"), "{msg}");
        assert!(msg.contains("step limit"), "{msg}");
        assert!(msg.contains(&Circuit::MAX_TRANSIENT_STEPS.to_string()), "{msg}");
        // A sane run is unaffected.
        assert!(c
            .run_transient(1.0e-6, 1.0e-8, Integration::BackwardEuler)
            .is_ok());
    }

    #[test]
    fn rc_step_reaches_63_percent_at_tau() {
        let c = rc_circuit();
        let tau = 1000.0 * 1e-6;
        let (times, sols) = c.run_transient(5.0 * tau, tau / 50.0, Integration::Trapezoidal).unwrap();
        // The sample at tau must exist: silently checking sample 50 would let a
        // wrong time base pass.
        let idx = times
            .iter()
            .position(|&t| (t - tau).abs() < 1e-12)
            .expect("the transient must contain a sample at tau");
        let v = c.node_voltage(&sols[idx], 2);
        let expect = 5.0 * (1.0 - (-1.0_f64).exp());
        assert!((v - expect).abs() / expect < 0.03, "v(tau)={v} expect {expect}");
        let v_end = c.node_voltage(sols.last().unwrap(), 2);
        assert!(v_end > 4.9, "settled {v_end}");
    }

    #[test]
    fn rc_step_backward_euler_close() {
        let c = rc_circuit();
        let tau = 1e-3;
        let (times, sols) = c.run_transient(5.0 * tau, tau / 100.0, Integration::BackwardEuler).unwrap();
        let idx = times
            .iter()
            .position(|&t| (t - tau).abs() < 1e-12)
            .expect("the transient must contain a sample at tau");
        let v = c.node_voltage(&sols[idx], 2);
        let expect = 5.0 * (1.0 - (-1.0_f64).exp());
        assert!((v - expect).abs() / expect < 0.03, "BE v(tau)={v} expect {expect}");
    }

    #[test]
    fn sine_current_source_drives_resistor() {
        // 1 mA peak, 1 kHz sine into 1 kOhm to ground: v(t) = sin(w t) volts.
        let mut c = Circuit::new(2);
        c.add(Element::CurrentSource {
            from: GND,
            to: 1,
            amps: 0.0,
            ac_a: 1e-3,
            wave: SourceWave::Sine { amplitude_v: 1e-3, freq_hz: 1000.0, phase_rad: 0.0 },
        });
        c.add(Element::Resistor { a: 1, b: GND, ohms: 1000.0 });
        let (times, sols) = c.run_transient(1e-3, 1e-5, Integration::BackwardEuler).unwrap();
        // Pick samples at t = T/4, T/2, 3T/4 (algebraic, so no integration error).
        for &(t, want) in &[(2.5e-4, 1.0), (5.0e-4, 0.0), (7.5e-4, -1.0)] {
            let idx = times.iter().position(|&x| (x - t).abs() < 1e-12).unwrap();
            let v = c.node_voltage(&sols[idx], 1);
            assert!((v - want).abs() < 1e-3, "v({t})={v} want {want}");
        }
    }

    #[test]
    fn current_source_defaults_to_dc() {
        // No wave field: old-style netlist must still give a DC answer.
        let mut c = Circuit::new(2);
        c.add(Element::CurrentSource { from: GND, to: 1, amps: 2e-3, ac_a: 0.0, wave: SourceWave::Dc });
        c.add(Element::Resistor { a: 1, b: GND, ohms: 500.0 });
        let x = c.dc_operating_point().unwrap();
        assert!((c.node_voltage(&x, 1) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn diode_half_wave_rectifier() {
        // Sine 10 Vpk 50 Hz -> diode -> 1k load.
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 0.0, wave: SourceWave::Sine { amplitude_v: 10.0, freq_hz: 50.0, phase_rad: 0.0 }, ac_v: 10.0 });
        c.add(Element::Diode { a: 1, b: 2, is_a: 1e-14, n: 1.0 });
        c.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        let mut st = TransientState::new();
        let dt = 1e-4;
        let mut vmax = 0.0_f64;
        let mut vmin = f64::INFINITY;
        for _ in 0..400 {
            let x = c.transient_step(&mut st, dt, Integration::Trapezoidal).unwrap();
            let v = c.node_voltage(&x, 2);
            vmax = vmax.max(v);
            vmin = vmin.min(v);
        }
        // Peak ≈ 10 - Vd(10mA) ≈ 10 - 0.72.
        assert!(vmax > 8.8 && vmax < 9.6, "rectifier peak {vmax}");
        assert!(vmin > -0.5, "reverse half should block: min {vmin}");
    }

    #[test]
    fn resistive_divider_dc_op() {
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 12.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 1, b: 2, ohms: 1000.0 });
        c.add(Element::Resistor { a: 2, b: GND, ohms: 2000.0 });
        let x = c.dc_operating_point().unwrap();
        assert!((c.node_voltage(&x, 2) - 8.0).abs() < 1e-9);
    }

    #[test]
    fn opamp_noninverting_gain() {
        // Node1: input 1 V, node2: -, node3: out. R1 (gnd..n) 1k, Rf (out..n) 9k => gain 10.
        let mut c = Circuit::new(4);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 1.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::OpAmp { out: 3, p: 1, n: 2, gain: 100_000.0, vss: -15.0, vdd: 15.0 });
        c.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        c.add(Element::Resistor { a: 3, b: 2, ohms: 9000.0 });
        let x = c.dc_operating_point().unwrap();
        let vo = c.node_voltage(&x, 3);
        assert!((vo - 10.0).abs() < 0.05, "opamp out {vo}");
    }

    /// A PMOS must source current from its source, not its drain.
    ///
    /// The PNP beside it was stamped with the NPN pattern and no test built one,
    /// so the PMOS gets the same treatment: source on a 5 V rail, gate at 4.0 V
    /// (`Vsg = 1.0 V` against a 0.7 V threshold), drain through 1 k to ground.
    /// A PMOS that conducts must pull its drain up towards the rail; one stamped
    /// with its terminals reversed pulls it negative.
    #[test]
    fn a_pmos_sources_current_from_its_source_not_its_drain() {
        let mut c = Circuit::new(4);
        // node 0 = ground, 1 = rail, 2 = gate, 3 = drain.
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 5.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::VoltageSource { a: 2, b: GND, dc_v: 4.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 3, b: GND, ohms: 1000.0 });
        c.add(Element::MosfetP { d: 3, g: 2, s: 1, k: 2.0e-3, vth_v: 0.7, lambda: 0.0 });
        let x = c.dc_operating_point().expect("a PMOS bias point exists");
        let vd = c.node_voltage(&x, 3);
        // Vsg = 1.0, Vov = 0.3. Saturation while Vsd > Vov, i.e. vd < 4.7:
        // Id = k*Vov^2 = 1.8e-4 A, so vd = 0.18 V.
        let id = 2.0e-3 * 0.3 * 0.3;
        let expected = id * 1000.0;
        assert!(
            vd > 0.0,
            "a PMOS with its source on +5 V must pull its drain up, got {vd} V"
        );
        assert!(
            (vd - expected).abs() < 0.05,
            "drain at {vd} V, saturation answer is {expected} V"
        );
    }

    #[test]
    fn an_opamp_that_cannot_reach_its_target_sits_on_its_rail() {
        // Non-inverting, gain 10, 2 V in: the ideal answer is 20 V, but the
        // supplies are +-15. A real op-amp saturates at the rail and its inputs
        // are then no longer equal (the feedback node sits at 1.5 V).
        let mut c = Circuit::new(4);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 2.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::OpAmp { out: 3, p: 1, n: 2, gain: 100_000.0, vss: -15.0, vdd: 15.0 });
        c.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        c.add(Element::Resistor { a: 3, b: 2, ohms: 9000.0 });
        let x = c.dc_operating_point().expect("a bias point exists");
        let vo = c.node_voltage(&x, 3);
        let vn = c.node_voltage(&x, 2);
        assert!(
            (vo - 15.0).abs() < 0.2,
            "the output must sit on the +15 V rail, it is at {vo} V"
        );
        assert!(
            (vn - 1.5).abs() < 0.05,
            "a saturated op-amp is not a virtual short: the fed-back node must be at \
             1.5 V, it is at {vn} V (the clamp is not in the circuit)"
        );

        // The other rail.
        let mut d = Circuit::new(4);
        d.add(Element::VoltageSource { a: 1, b: GND, dc_v: -2.0, wave: SourceWave::Dc, ac_v: 0.0 });
        d.add(Element::OpAmp { out: 3, p: 1, n: 2, gain: 100_000.0, vss: -15.0, vdd: 15.0 });
        d.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        d.add(Element::Resistor { a: 3, b: 2, ohms: 9000.0 });
        let y = d.dc_operating_point().expect("a bias point exists");
        let vo = d.node_voltage(&y, 3);
        assert!(
            (vo + 15.0).abs() < 0.2,
            "the output must sit on the -15 V rail, it is at {vo} V"
        );
    }

    #[test]
    fn an_opamp_ac_sweep_uses_the_gain_it_actually_has() {
        // Non-inverting, gain 10, 100 Hz: the closed-loop magnitude is 10. The
        // row used to be an infinite-gain virtual short, so the sweep and the
        // DC solve could disagree about what the amplifier was.
        let mut c = Circuit::new(4);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 0.0, wave: SourceWave::Dc, ac_v: 1.0 });
        c.add(Element::OpAmp { out: 3, p: 1, n: 2, gain: 100_000.0, vss: -15.0, vdd: 15.0 });
        c.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        c.add(Element::Resistor { a: 3, b: 2, ohms: 9000.0 });
        let sweep = c.ac_sweep(&[100.0]).expect("an AC sweep exists");
        let (re, im) = sweep[0][2]; // node 3, ground excluded
        let mag = re.hypot(im);
        assert!(
            (mag - 10.0).abs() < 0.05,
            "closed-loop AC gain {mag}, expected 10"
        );

        // The same stage driven onto its rail: a saturated amplifier has no
        // small-signal gain left, whatever the open-loop number says.
        let mut s = Circuit::new(4);
        s.add(Element::VoltageSource { a: 1, b: GND, dc_v: 2.0, wave: SourceWave::Dc, ac_v: 1.0 });
        s.add(Element::OpAmp { out: 3, p: 1, n: 2, gain: 100_000.0, vss: -15.0, vdd: 15.0 });
        s.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        s.add(Element::Resistor { a: 3, b: 2, ohms: 9000.0 });
        let sat = s.ac_sweep(&[100.0]).expect("an AC sweep exists");
        let (re, im) = sat[0][2];
        let mag = re.hypot(im);
        assert!(
            mag < 0.01,
            "a saturated op-amp must have no small-signal gain, got {mag}"
        );
    }

    #[test]
    fn an_opamp_closed_loop_gain_follows_its_open_loop_gain() {
        // Gain 100, feedback factor beta = R1/(R1 + Rf) = 0.1. The closed-loop
        // gain is A/(1 + A*beta) = 100/11 = 9.0909..., not 10: `gain` is a real
        // finite gain, not a number carried in the struct and ignored. The old
        // row enforced vp = vn unconditionally and returned 10 for every gain.
        let mut c = Circuit::new(4);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 1.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::OpAmp { out: 3, p: 1, n: 2, gain: 100.0, vss: -15.0, vdd: 15.0 });
        c.add(Element::Resistor { a: 2, b: GND, ohms: 1000.0 });
        c.add(Element::Resistor { a: 3, b: 2, ohms: 9000.0 });
        let x = c.dc_operating_point().expect("a bias point exists");
        let vo = c.node_voltage(&x, 3);
        let expected = 100.0 / 11.0;
        assert!(
            (vo - expected).abs() < 0.02,
            "output {vo} V, finite-gain answer is {expected} V"
        );
    }

    #[test]
    fn mosfet_switch_passes_current() {
        // NMOS: gate 5 V, drain via 100 ohm to 5 V, source gnd. Vgs=5, Vth=2.
        let mut c = Circuit::new(4);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 5.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::VoltageSource { a: 2, b: GND, dc_v: 5.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 1, b: 3, ohms: 100.0 });
        c.add(Element::MosfetN { d: 3, g: 2, s: GND, k: 0.05, vth_v: 2.0, lambda: 0.0 });
        let x = c.dc_operating_point().unwrap();
        let vd = c.node_voltage(&x, 3);
        // Triode root of (5-vd)/100 = k(2*vov*vd - vd^2), vov=3:
        // 5vd^2 - 31vd + 5 = 0 -> vd = (31 - sqrt(861))/10.
        let vd_exp = (31.0 - (861.0_f64).sqrt()) / 10.0;
        assert!((vd - vd_exp).abs() < 0.01, "mosfet vd {vd} expect {vd_exp}");
    }

    /// A PNP transistor must conduct in the PNP direction.
    ///
    /// It did not. `device_currents` returned `(c, +ic), (b, +ib), (e, -(ib+ic))`
    /// for both polarities, which is the NPN stamp: current entering the
    /// collector and leaving the emitter. A PNP's current enters the **emitter**
    /// and leaves the collector and the base, so the model had the right
    /// magnitudes on the wrong terminals. `bjt_currents`'s `sign` argument was
    /// discarded (`let _ = sign;`) and no test ever built a PNP, so the whole
    /// device type was dead code that looked alive.
    ///
    /// The circuit: emitter on a 5 V rail, base held at 4.4 V (a stiff source,
    /// so Veb = 0.6 V), collector through 1 k to ground. Forward active, the
    /// collector sits at `beta * Is * exp(Veb/Vt) * 1k`. With `beta = 20` and
    /// `Is = 1e-14` that is about 2.4 V, well inside forward active
    /// (`Vce = 2.6 V`), so the answer is not a saturation limit.
    #[test]
    fn a_pnp_conducts_from_its_emitter_not_into_its_collector() {
        let mut c = Circuit::new(4);
        // node 0 is ground by convention: 1 = VCC, 2 = base, 3 = collector.
        c.add(Element::VoltageSource {
            a: 1,
            b: 0,
            dc_v: 5.0,
            wave: SourceWave::Dc,
            ac_v: 0.0,
        });
        c.add(Element::VoltageSource {
            a: 2,
            b: 0,
            dc_v: 4.4,
            wave: SourceWave::Dc,
            ac_v: 0.0,
        });
        c.add(Element::Resistor { a: 3, b: 0, ohms: 1000.0 });
        c.add(Element::BjtPnp {
            c: 3,
            b: 2,
            e: 1,
            beta: 20.0,
            is_a: 1.0e-14,
        });
        let x = c.dc_operating_point().expect("a PNP bias point exists");
        let vc = c.node_voltage(&x, 3);
        let ve = c.node_voltage(&x, 1);
        let vb = c.node_voltage(&x, 2);
        assert!(
            (ve - 5.0).abs() < 1.0e-6 && (vb - 4.4).abs() < 1.0e-6,
            "the rails must be 5.0 / 4.4 V, got {ve} / {vb}"
        );
        let vev = ve - vb;
        let ic = 20.0 * 1.0e-14 * ((vev / VT).exp() - 1.0) * (1.0 - (-(ve - vc) / VT).exp());
        let expected = (ic * 1000.0).clamp(0.0, 4.0);
        assert!(
            vc > 0.1,
            "a PNP with its emitter up must pull its collector up, got {vc} V"
        );
        // The premise of a relative comparison is asserted, not floored: the
        // forward-active answer is volts here, so dividing by it is meaningful.
        assert!(
            expected > 1.0,
            "the forward-active collector answer must be volts, got {expected} V"
        );
        assert!(
            (vc - expected).abs() / expected < 0.08,
            "collector at {vc} V, forward-active answer is {expected} V"
        );
        assert!(vc < vb - 0.2, "the device must be forward active, not saturated");
    }

    #[test]
    fn bjt_common_emitter_switch() {
        // Base via 10k to 5 V, collector via 1k to 5 V, emitter gnd.
        let mut c = Circuit::new(4);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 5.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 1, b: 2, ohms: 10_000.0 });
        c.add(Element::Resistor { a: 1, b: 3, ohms: 1000.0 });
        c.add(Element::BjtNpn { c: 3, b: 2, e: GND, beta: 100.0, is_a: 1e-14 });
        let x = c.dc_operating_point().unwrap();
        let vc = c.node_voltage(&x, 3);
        let vb = c.node_voltage(&x, 2);
        assert!(vb > 0.5 && vb < 1.0, "vbe {vb}");
        assert!(vc < 1.0, "saturated collector {vc}");
    }

    #[test]
    fn ac_rc_lowpass_cutoff() {
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 0.0, wave: SourceWave::Dc, ac_v: 1.0 });
        c.add(Element::Resistor { a: 1, b: 2, ohms: 1000.0 });
        c.add(Element::Capacitor { a: 2, b: GND, farads: 1e-6 });
        let fc = 1.0 / (2.0 * std::f64::consts::PI * 1000.0 * 1e-6);
        let sols = c.ac_sweep(&[fc * 0.1, fc, fc * 10.0]).unwrap();
        let mag = |s: &Vec<(f64, f64)>, node: usize| s[node - 1].0.hypot(s[node - 1].1);
        assert!(mag(&sols[0], 2) > 0.95, "low f {}", mag(&sols[0], 2));
        assert!((mag(&sols[1], 2) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02, "fc mag {}", mag(&sols[1], 2));
        assert!(mag(&sols[2], 2) < 0.12, "high f {}", mag(&sols[2], 2));
    }

    #[test]
    fn digital_inverter_truth_and_delay() {
        let mut d = DigitalCircuit::new(3.3, 0.0);
        d.add_gate(Gate { name: "inv".into(), kind: GateKind::Not, inputs: vec!["a".into()], output: "y".into(), delay_s: 10e-9 });
        let tt = d.truth_table(&["a"], &["y"]).expect("inverter truth table");
        assert_eq!(tt, vec![(vec![false], vec![true]), (vec![true], vec![false])]);
        d.set_input("a", false, 0.0);
        d.update_to(5e-9);
        assert!(!d.get("y").expect("y is a gate output"), "output before delay");
        d.update_to(15e-9);
        assert!(d.get("y").expect("y is a gate output"), "output after delay");
        d.set_input("a", true, 20e-9);
        d.update_to(25e-9);
        assert!(d.get("y").expect("y is a gate output"));
        d.update_to(35e-9);
        assert!(!d.get("y").expect("y is a gate output"));
    }

    #[test]
    fn a_gate_reading_a_misspelled_net_is_refused_not_read_as_zero() {
        let mut d = DigitalCircuit::new(3.3, 0.0);
        d.add_gate(Gate {
            name: "inv".into(),
            kind: GateKind::Not,
            inputs: vec!["ennable".into()],
            output: "y".into(),
            delay_s: 1e-9,
        });
        d.set_input("enable", true, 0.0);
        let err = d.validate().expect_err("a misspelled net must be refused");
        assert!(err.to_string().contains("ennable"), "{err}");
        assert!(err.to_string().contains("check the name"), "{err}");
        // A net produced by the gate itself is fine.
        let mut ok = DigitalCircuit::new(3.3, 0.0);
        ok.add_gate(Gate {
            name: "inv".into(),
            kind: GateKind::Not,
            inputs: vec!["enable".into()],
            output: "y".into(),
            delay_s: 1e-9,
        });
        ok.set_input("enable", true, 0.0);
        assert!(ok.validate().is_ok(), "{:?}", ok.validate().err());
    }

    #[test]
    fn two_gates_driving_one_net_are_refused() {
        let mut d = DigitalCircuit::new(3.3, 0.0);
        for name in ["a", "b"] {
            d.add_gate(Gate {
                name: name.into(),
                kind: GateKind::Buffer,
                inputs: vec!["in".into()],
                output: "out".into(),
                delay_s: 1e-9,
            });
        }
        d.set_input("in", false, 0.0);
        let err = d.validate().expect_err("a shared driver must be refused");
        assert!(err.to_string().contains("both drive net 'out'"), "{err}");

        // A negative delay is refused too: it would schedule events in the past.
        let mut neg = DigitalCircuit::new(3.3, 0.0);
        neg.add_gate(Gate {
            name: "bad".into(),
            kind: GateKind::Buffer,
            inputs: vec!["in".into()],
            output: "out".into(),
            delay_s: -1e-9,
        });
        neg.set_input("in", false, 0.0);
        let err = neg.validate().expect_err("a negative delay must be refused");
        assert!(err.to_string().contains("propagation delay"), "{err}");

        // And a AND gate with one input is a typo, not a gate.
        let mut one = DigitalCircuit::new(3.3, 0.0);
        one.add_gate(Gate {
            name: "and1".into(),
            kind: GateKind::And,
            inputs: vec!["in".into()],
            output: "out".into(),
            delay_s: 1e-9,
        });
        one.set_input("in", false, 0.0);
        let err = one.validate().expect_err("a one-input AND must be refused");
        assert!(err.to_string().contains("takes 1 input"), "{err}");
    }

    #[test]
    fn a_delay_free_loop_has_no_truth_table_and_says_so() {
        // y = !y: no fixed point, so no settled row exists.
        let mut d = DigitalCircuit::new(3.3, 0.0);
        d.add_gate(Gate {
            name: "rev".into(),
            kind: GateKind::Not,
            inputs: vec!["a".into()],
            output: "a".into(),
            delay_s: 10e-9,
        });
        let err = d
            .truth_table(&[], &["a"])
            .expect_err("a self-inverting net has no truth table");
        assert!(err.to_string().contains("did not settle"), "{err}");
        assert!(err.to_string().contains("delay-free loop"), "{err}");

        // A ring with no delay is refused outright: the event loop used to
        // settle on a self-inconsistent state (a reads false, b reads true,
        // while a = !b) and report it as if it were a solution.
        let mut ring = DigitalCircuit::new(3.3, 0.0);
        for (name, input, output) in [("i1", "b", "a"), ("i2", "a", "b")] {
            ring.add_gate(Gate {
                name: name.into(),
                kind: GateKind::Not,
                inputs: vec![input.into()],
                output: output.into(),
                delay_s: 0.0,
            });
        }
        let err = ring
            .validate()
            .expect_err("a delay-free ring must be refused");
        assert!(err.to_string().contains("no delay anywhere in the loop"), "{err}");

        // The same ring with a real gate delay is a ring oscillator: legal, and
        // the event path runs it without claiming to have settled.
        let mut osc = DigitalCircuit::new(3.3, 0.0);
        for (name, input, output) in [("i1", "b", "a"), ("i2", "a", "b")] {
            osc.add_gate(Gate {
                name: name.into(),
                kind: GateKind::Not,
                inputs: vec![input.into()],
                output: output.into(),
                delay_s: 5e-9,
            });
        }
        assert!(osc.validate().is_ok(), "{:?}", osc.validate().err());
        osc.set_input("a", false, 0.0);
        let t0 = osc.get("b").expect("b is a gate output");
        osc.update_to(4e-9);
        assert_eq!(
            osc.get("b").expect("b is a gate output"),
            t0,
            "nothing may change before one gate delay"
        );
        osc.update_to(6e-9);
        assert_ne!(
            osc.get("b").expect("b is a gate output"),
            t0,
            "after 5 ns the ring must have toggled"
        );
    }

    #[test]
    fn a_misspelled_net_read_is_refused_not_reported_low() {
        // `get` used to return `false` for any name the netlist did not carry,
        // so `get("outp")` read exactly like a net that is genuinely low.
        let mut d = DigitalCircuit::new(3.3, 0.0);
        d.add_gate(Gate {
            name: "inv".into(),
            kind: GateKind::Not,
            inputs: vec!["a".into()],
            output: "y".into(),
            delay_s: 1e-9,
        });
        d.set_input("a", true, 0.0);
        d.update_to(5e-9);

        let err = d.get("yy").expect_err("a misspelled net must be refused");
        let msg = err.to_string();
        assert!(msg.contains("'yy'"), "{msg}");
        assert!(msg.contains('a') && msg.contains('y'), "known nets must be named: {msg}");
        assert!(d.voltage_of("yy").is_err(), "the pin read must refuse too");

        // A real net that happens to be low is still `Ok(false)`, so the check
        // is not simply always failing: an inverted false is a high.
        d.set_input("a", false, 0.0);
        d.update_to(15e-9);
        assert!(d.get("y").expect("y exists"));
        assert_eq!(d.voltage_of("y").expect("y exists"), 3.3);
        // ... and the low case: drive the input high and the output follows low.
        d.set_input("a", true, 20e-9);
        d.update_to(25e-9);
        assert!(!d.get("y").expect("y exists"));
        assert_eq!(d.voltage_of("y").expect("y exists"), 0.0);
    }

    #[test]
    fn a_truth_table_for_a_misspelled_output_is_refused() {
        let mut d = DigitalCircuit::new(3.3, 0.0);
        d.add_gate(Gate {
            name: "inv".into(),
            kind: GateKind::Not,
            inputs: vec!["a".into()],
            output: "y".into(),
            delay_s: 1e-9,
        });
        let err = d
            .truth_table(&["a"], &["yy"])
            .expect_err("a misspelled output must be refused");
        assert!(err.to_string().contains("'yy'"), "{err}");
        // The real columns still work, and the input order is honoured.
        let tt = d.truth_table(&["a"], &["a", "y"]).expect("valid table");
        assert_eq!(tt.len(), 2);
        assert_eq!(tt[0].1, vec![false, true]);
        assert_eq!(tt[1].1, vec![true, false]);
    }

    #[test]
    fn digital_drives_rc_analog_node() {
        // Gate output drives RC through a voltage source whose value follows
        // the digital signal; analog node must settle to the logic level.
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 0.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 1, b: 2, ohms: 1000.0 });
        c.add(Element::Capacitor { a: 2, b: GND, farads: 1e-6 });
        let mut d = DigitalCircuit::new(3.3, 0.0);
        d.add_gate(Gate { name: "buf".into(), kind: GateKind::Buffer, inputs: vec!["in".into()], output: "out".into(), delay_s: 5e-6 });
        let mut st = TransientState::new();
        d.set_input("in", true, 0.0);
        let dt = 2e-6;
        let mut last_v = 0.0;
        for step in 0..4000 {
            let t = st.time();
            d.update_to(t);
            let level = d.voltage_of("out").expect("out is the gate output");
            if let Element::VoltageSource { dc_v, .. } = &mut c.elements[0] { *dc_v = level; }
            let x = c.transient_step(&mut st, dt, Integration::Trapezoidal).unwrap();
            last_v = c.node_voltage(&x, 2);
            let _ = step;
        }
        assert!((last_v - 3.3).abs() < 0.05, "rc settled to {last_v}");
    }

    #[test]
    fn motor_coupled_speed_and_thrust() {
        let m = MotorModel::new();
        let mut s = MotorState { current_a: 0.0, omega_rad_s: 0.0 };
        let v = 12.0;
        for _ in 0..200_000 {
            m.step(&mut s, v, 0.0, 1e-4).unwrap();
        }
        let w_exp = m.steady_speed(v).unwrap();
        assert!((s.omega_rad_s - w_exp).abs() / w_exp < 0.03,
            "omega {} vs analytic {w_exp}", s.omega_rad_s);
        let thrust = m.thrust_n(&s);
        let thrust_exp = m.thrust_ct * w_exp * w_exp;
        assert!((thrust - thrust_exp).abs() / thrust_exp < 0.06);
        assert!(s.current_a > 0.0);
    }

    /// The old `step` ended in `if omega < 0 { omega = 0 }`, so a motor driven
    /// by a negative supply was clipped at a standstill and reported as stalled.
    /// A real machine turns the other way, its back-EMF flips, and its thrust
    /// reverses.
    #[test]
    fn a_back_driven_motor_keeps_its_negative_speed() {
        let m = MotorModel::new();
        let mut s = MotorState { current_a: 0.0, omega_rad_s: 0.0 };
        let v = -12.0;
        for _ in 0..200_000 {
            m.step(&mut s, v, 0.0, 1e-4).unwrap();
        }
        let w_exp = m.steady_speed(v).unwrap();
  assert!(w_exp < 0.0, "a reversed supply must give a reversed analytic speed");
        assert!(
            s.omega_rad_s < -0.9 * w_exp.abs(),
   "reverse drive settled at {} rad/s, analytic {w_exp}",
            s.omega_rad_s
        );
        assert!(
            m.thrust_n(&s) < 0.0,
   "a reversing rotor pushes backwards, not forwards"
        );
        // Coulomb friction opposes rotation in *either* direction, so the machine
        // is not antisymmetric about zero: a reversed supply must also overcome
        // friction, which makes the reversed speed slightly faster. Without
        // friction the balance is odd in the voltage and the two magnitudes match
        // exactly, which pins the asymmetry to the friction term and not to a
        // stray sign.
        let no_friction = MotorModel { coulomb_n_m: 0.0, ..m };
        assert!(
            (no_friction.steady_speed(-12.0).unwrap() + no_friction.steady_speed(12.0).unwrap())
                .abs()
                < 1e-9,
   "without Coulomb friction the steady-speed balance must be odd in V"
        );
        let forward = m.steady_speed(12.0).unwrap();
        assert!(
            w_exp.abs() > forward,
   "reversed speed {} should exceed forward {forward} because friction acts both ways",
            w_exp.abs()
        );
    }

    /// Coulomb friction is bounded and resistive: it may bring the shaft to rest,
    /// but on its own it can never spin it backwards. Integrated without that
    /// rule, `coulomb * signum(omega)` drives a stationary shaft negative and the
    /// old clamp hid the excursion instead of the model preventing it.
    #[test]
    fn coulomb_friction_stops_the_shaft_without_reversing_it() {
        let m = MotorModel::new();
        let mut s = MotorState { current_a: 0.0, omega_rad_s: 0.0 };
        for _ in 0..10_000 {
            m.step(&mut s, 0.0, 0.0, 1e-4).unwrap();
        }
  assert_eq!(s.omega_rad_s, 0.0, "a shaft at rest must stay at rest");
        assert_eq!(s.current_a, 0.0);

        // Coasting down from a high speed reaches exactly zero and stays there.
        let mut s = MotorState { current_a: 0.0, omega_rad_s: 40.0 };
        let mut touched = false;
        for _ in 0..200_000 {
            m.step(&mut s, 0.0, 0.0, 1e-4).unwrap();
  assert!(s.omega_rad_s >= 0.0, "coasted through zero: {}", s.omega_rad_s);
            if s.omega_rad_s == 0.0 {
                touched = true;
            }
        }
  assert!(touched, "the coast never reached rest");
        assert_eq!(s.omega_rad_s, 0.0);
    }

    /// Every parameter the step divides by used to have a `.max(1e-..)` floor, so
    /// a motor with zero inductance or zero inertia produced a plausible number
    /// from an impossible model. Each is refused, by name.
    #[test]
    fn a_bad_motor_parameter_is_refused_by_name() {
        let base = MotorModel::new();
        for (field, break_it) in [
  ("resistance_ohm", (|m: &mut MotorModel| m.resistance_ohm = 0.0) as fn(&mut MotorModel)),
  ("inductance_h", |m: &mut MotorModel| m.inductance_h = 0.0),
  ("ke_v_per_rad_s", |m: &mut MotorModel| m.ke_v_per_rad_s = -0.02),
  ("kt_n_m_per_a", |m: &mut MotorModel| m.kt_n_m_per_a = f64::NAN),
  ("inertia_kg_m2", |m: &mut MotorModel| m.inertia_kg_m2 = 0.0),
  ("viscous_n_m_s", |m: &mut MotorModel| m.viscous_n_m_s = -1e-3),
        ] {
            let mut m = base;
            break_it(&mut m);
            let mut s = MotorState { current_a: 0.0, omega_rad_s: 0.0 };
            let err = m
                .step(&mut s, 12.0, 0.0, 1e-4)
  .expect_err("an impossible motor must be refused");
            let msg = err.to_string();
  assert!(msg.contains(field), "{field} not named in: {msg}");
  assert!(m.steady_speed(12.0).is_err(), "{field}: steady_speed accepted it");
        }

        // A negative load torque is a driving torque wearing a load's name.
        let mut s = MotorState { current_a: 0.0, omega_rad_s: 0.0 };
        let err = base
            .step(&mut s, 12.0, -0.01, 1e-4)
  .expect_err("a negative load must be refused, not abs()-ed");
  assert!(err.to_string().contains("load_torque_n_m"), "{err}");
  assert_eq!(s.omega_rad_s, 0.0, "a refused step must not move the state");

        for bad_dt in [0.0, -1e-4, f64::INFINITY] {
            let msg = base
                .step(&mut s, 12.0, 0.0, bad_dt)
  .expect_err("a bad step must be refused")
                .to_string();
  assert!(msg.contains("dt_s"), "{msg}");
        }
        let msg = base
            .step(&mut s, f64::NAN, 0.0, 1e-4)
  .expect_err("a NaN supply must be refused")
            .to_string();
  assert!(msg.contains("voltage_v"), "{msg}");
    }

    #[test]
    fn rl_step_inductor_current() {
        // V=10, R=10, L=1mH: tau=0.1 ms, final I=1 A.
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource { a: 1, b: GND, dc_v: 10.0, wave: SourceWave::Dc, ac_v: 0.0 });
        c.add(Element::Resistor { a: 1, b: 2, ohms: 10.0 });
        c.add(Element::Inductor { a: 2, b: GND, henrys: 1e-3 });
        let mut st = TransientState::new();
        let dt = 1e-5;
        let mut i_end = 0.0;
        for _ in 0..100 {
            let x = c.transient_step(&mut st, dt, Integration::Trapezoidal).unwrap();
            // Branch currents follow the element order: V source at 0,
            // inductor at 2, so the inductor current is unknown index 3.
            i_end = x[3];
        }
        assert!((i_end - 1.0).abs() < 0.05, "inductor current {i_end}");
    }

    /// Every device value used to be floored instead of checked, and one of the
    /// floors was a panic: `f64::clamp(vss, vdd)` aborts when `vss > vdd`, so a
    /// mistyped supply rail killed the process. This gate drives each bad value
    /// through the real entry point and requires a named error.
    #[test]
    fn an_unphysical_element_is_refused_by_name_not_floored() {
        let gnd = GND;
        let check = |e: Element, needle: &str| {
            let mut c = Circuit::new(4);
            c.add(Element::VoltageSource {
                a: 1,
                b: gnd,
                dc_v: 5.0,
                wave: SourceWave::Dc,
                ac_v: 0.0,
            });
            c.add(e);
            let err = c
                .dc_operating_point()
  .expect_err("an unphysical element must be refused");
            let msg = err.to_string();
  assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
        };

        // A negative value is not a near-short.
        check(
            Element::Resistor { a: 2, b: gnd, ohms: -100.0 },
   "(ohms)",
        );
        check(
            Element::Inductor { a: 2, b: gnd, henrys: -1e-3 },
   "(henrys)",
        );
        check(
            Element::Capacitor { a: 2, b: gnd, farads: -1e-6 },
   "(farads)",
        );
        // An inverted op-amp supply is a refusal, not a clamp panic.
        check(
            Element::OpAmp { out: 2, p: 1, n: gnd, gain: 1e6, vss: 5.0, vdd: 0.0 },
   "vdd",
        );
        // Device parameters that cannot be zero or negative.
        check(
            Element::Diode { a: 1, b: 2, is_a: 0.0, n: 1.0 },
   "is_a",
        );
        check(
            Element::MosfetN { d: 2, g: 1, s: gnd, k: -1e-3, vth_v: 2.0, lambda: 0.01 },
   "k",
        );
        // A 0 Hz waveform is not a sine.
        check(
            Element::VoltageSource {
                a: 2,
                b: gnd,
                dc_v: 0.0,
                wave: SourceWave::Sine { amplitude_v: 1.0, freq_hz: 0.0, phase_rad: 0.0 },
                ac_v: 0.0,
            },
   "freq_hz",
        );

        // A 0 ohm resistor is not a short: it used to be floored to 1e-12 S and
        // "solved" as a 1 Teraohm conductor. SPICE refuses it for the same
        // reason, and the ideal short is a 0 V source. Prove both halves.
  check(Element::Resistor { a: 2, b: gnd, ohms: 0.0 }, "(ohms)");
  check(Element::Inductor { a: 2, b: gnd, henrys: 0.0 }, "(henrys)");
        let mut short = Circuit::new(3);
        short.add(Element::VoltageSource {
            a: 1,
            b: gnd,
            dc_v: 5.0,
            wave: SourceWave::Dc,
            ac_v: 0.0,
        });
        short.add(Element::VoltageSource {
            a: 1,
            b: 2,
            dc_v: 0.0,
            wave: SourceWave::Dc,
            ac_v: 0.0,
        });
        short.add(Element::Resistor { a: 2, b: gnd, ohms: 1000.0 });
  let x = short.dc_operating_point().expect("a 0 V source is a legal short");
        assert!((short.node_voltage(&x, 2) - 5.0).abs() < 1e-6);

        // A 0 F capacitor is a legal open circuit.
        let mut open = Circuit::new(3);
        open.add(Element::VoltageSource {
            a: 1,
            b: gnd,
            dc_v: 5.0,
            wave: SourceWave::Dc,
            ac_v: 0.0,
        });
        open.add(Element::Capacitor { a: 1, b: 2, farads: 0.0 });
        open.add(Element::Resistor { a: 2, b: gnd, ohms: 1000.0 });
  open.dc_operating_point().expect("0 F is an open, not an error");

        // And a healthy op-amp is still accepted.
        let mut amp = Circuit::new(3);
        amp.add(Element::VoltageSource {
            a: 1,
            b: gnd,
            dc_v: 1.0,
            wave: SourceWave::Dc,
            ac_v: 0.0,
        });
        amp.add(Element::OpAmp { out: 2, p: 1, n: gnd, gain: 1e6, vss: -15.0, vdd: 15.0 });
        amp.add(Element::Resistor { a: 2, b: 1, ohms: 1000.0 });
  amp.validate_elements().expect("a sane op-amp is valid");
}

    /// Mutual inductance: the turns ratio is measurable from the open-circuit
    /// secondary voltage, and the loaded input impedance matches the
    /// transformer's own T-model. Before the `Mutual` stamp the second winding
    /// was an unrelated inductor, so both numbers were wrong.
    #[test]
    fn coupled_inductors_give_the_turns_ratio_and_the_reflected_impedance() {
        // (re, im) helpers: the AC solution is complex and there is no complex
        // type in this crate.
        fn add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
            (a.0 + b.0, a.1 + b.1)
        }
        fn mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
            (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
        }
        fn div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
            let d = b.0 * b.0 + b.1 * b.1;
            ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
        }

        for turns in [1.0_f64, 2.0] {
            let l1 = 1.0e-2;
            let l2 = l1 * turns * turns;
            // A real coupling: k just below 1, so |M| < sqrt(L1 L2) holds.
            let k = 0.9999;
            let m = k * (l1 * l2).sqrt();
            let freq = 1.0e3;
            let omega = std::f64::consts::TAU * freq;

            // Loaded secondary: the input impedance must match the T-model
            //   Zin = jw(L1 - M) + (jwM) || (j.w(L2 - M) + R),
            // and the secondary voltage must follow from that same model.
            let r_load = 50.0;
            // A series resistance is not decoration: a voltage source directly
            // across an inductor is a short at DC and the operating point is
            // singular, which is a property of the circuit and not of the
            // coupling.
            let r_series = 1.0;
            let mut loaded = Circuit::new(4);
            loaded.add(Element::VoltageSource {
                a: 3,
                b: GND,
                dc_v: 0.0,
                wave: SourceWave::Dc,
                ac_v: 1.0,
            });
            loaded.add(Element::Resistor {
                a: 3,
                b: 1,
                ohms: r_series,
            });
            loaded.add(Element::Inductor { a: 1, b: GND, henrys: l1 });
            loaded.add(Element::Inductor { a: 2, b: GND, henrys: l2 });
            loaded.add(Element::Mutual {
                first: 2,
                second: 3,
                henrys_m: m,
                reverse_dot: false,
            });
            loaded.add(Element::Resistor {
                a: 2,
                b: GND,
                ohms: r_load,
            });
            let sols = loaded.ac_sweep(&[freq]).unwrap();
            let x = &sols[0];
            // The sweep returns node voltages (ground omitted): v1 = x[0],
            // v2 = x[1], source node = x[2]. The input current is the drop across
            // the series resistor, so the coupling is measured, not assumed.
            let v1 = x[0];
            let v2_measured = x[1];
            let v3 = x[2];
            let i_in = div(add(v3, (-v1.0, -v1.1)), (r_series, 0.0));
            let v_in = (1.0, 0.0);
            let z_total = div(v_in, i_in);
            let z_in = add(z_total, (-r_series, 0.0));

            let jw = (0.0, omega);
            let z_m = mul(jw, (m, 0.0));
            let z1 = mul(jw, (l1 - m, 0.0));
            let z2 = mul(jw, (l2 - m, 0.0));
            let branch = add(z2, (r_load, 0.0));
            let parallel = div(mul(z_m, branch), add(z_m, branch));
            let expected = add(z1, parallel);
            // Secondary voltage from the same model: the coupled source feeds a
            // divider between j.w(L2 - M) and the load.
            let i1 = div((1.0, 0.0), add((r_series, 0.0), expected));
            // Current division: the coupled source feeds the parallel pair of
            // the magnetising branch and the secondary branch.
            let i2 = div(mul(i1, z_m), add(z_m, branch));
            let v2_expected = mul(i2, (r_load, 0.0));
            let v2_err = ((v2_measured.0 - v2_expected.0).powi(2)
                + (v2_measured.1 - v2_expected.1).powi(2))
                .sqrt()
                / (v2_expected.0 * v2_expected.0 + v2_expected.1 * v2_expected.1).sqrt();
            println!(
                "mutual: turns {turns}: secondary voltage {:.4} vs model {:.4} ({:.4}%)",
                (v2_measured.0 * v2_measured.0 + v2_measured.1 * v2_measured.1).sqrt(),
                (v2_expected.0 * v2_expected.0 + v2_expected.1 * v2_expected.1).sqrt(),
                100.0 * v2_err
            );
            assert!(
                v2_err < 0.01,
                "turns {turns}: secondary voltage is {v2_err:.4} from the model"
            );
            let err = ((z_in.0 - expected.0).powi(2) + (z_in.1 - expected.1).powi(2)).sqrt()
                / (expected.0 * expected.0 + expected.1 * expected.1).sqrt();
            println!(
                "mutual: turns {turns}: Zin {:.4}{:+.4}j, T-model {:.4}{:+.4}j, error \
                 {:.4}%",
                z_in.0,
                z_in.1,
                expected.0,
                expected.1,
                100.0 * err
            );
            assert!(
                err < 0.01,
                "turns {turns}: input impedance is {err:.4} from the T-model"
            );
        }
    }

    /// A coupling above the geometric mean is not a passive network.
    #[test]
    fn a_coupling_past_the_geometric_mean_is_refused_by_name() {
        let mut c = Circuit::new(3);
        c.add(Element::Inductor { a: 1, b: GND, henrys: 1.0e-3 });
        c.add(Element::Inductor { a: 2, b: GND, henrys: 4.0e-3 });
        c.add(Element::Mutual {
            first: 0,
            second: 1,
            henrys_m: 2.5e-3, // sqrt(1e-3 * 4e-3) = 2e-3
            reverse_dot: false,
        });
        let err = c.validate_elements().unwrap_err().to_string();
        assert!(
            err.contains("mutual.henrys_m") && err.contains("passive"),
            "error was: {err}"
        );

        // A coupling that names something other than an inductor is refused too.
        let mut bad = Circuit::new(3);
        bad.add(Element::Resistor { a: 1, b: GND, ohms: 10.0 });
        bad.add(Element::Inductor { a: 2, b: GND, henrys: 1.0e-3 });
        bad.add(Element::Mutual {
            first: 0,
            second: 1,
            henrys_m: 1.0e-4,
            reverse_dot: false,
        });
        let err = bad.validate_elements().unwrap_err().to_string();
        assert!(err.contains("not an Inductor"), "error was: {err}");
    }

    /// `Circuit`'s fields are public, so `Circuit { elements: vec![], n_nodes: 0 }`
    /// is constructible; `n_nodes - 1` then underflows. `validate_elements`
    /// refuses it by name and `dc_operating_point` propagates that refusal.
    #[test]
    fn a_zero_node_circuit_is_refused_not_underflowed() {
        let bad = Circuit { elements: Vec::new(), n_nodes: 0 };
        let err = bad.validate_elements().unwrap_err().to_string();
        assert!(err.contains("0 nodes") && err.contains("ground"), "error was: {err}");
        let err = bad.dc_operating_point().unwrap_err().to_string();
        assert!(err.contains("0 nodes"), "dc_operating_point: {err}");
        assert!(bad.transient_step(&mut TransientState::new(), 1e-3, Integration::BackwardEuler).is_err());
        assert!(bad.ac_sweep(&[100.0]).is_err());
    }

    /// A negative sweep frequency used to be swept as `|f|` with no warning.
    #[test]
    fn a_negative_sweep_frequency_is_refused() {
        let mut c = Circuit::new(2);
        c.add(Element::VoltageSource {
            a: 1,
            b: GND,
            dc_v: 1.0,
            wave: SourceWave::Dc,
            ac_v: 1.0,
        });
        c.add(Element::Resistor { a: 1, b: GND, ohms: 1000.0 });
  c.ac_sweep(&[10.0, 100.0]).expect("a positive sweep is legal");
        let err = c
            .ac_sweep(&[-10.0])
  .expect_err("a negative frequency is not a frequency");
  assert!(err.to_string().contains("hertz"), "{err}");
    }
}

/// Sub-solver hooks: the seam `blackbird-ext-host` reaches through a
/// `device-stamp` capability.
#[cfg(test)]
mod hook_tests {
    use super::*;

    /// Diode `1 -> 2` feeding a 1 k load from a 5 V source, with an AC drive on
    /// the source so the small-signal path has something to measure.
    fn diode_circuit() -> Circuit {
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource {
            a: 1,
            b: GND,
            dc_v: 5.0,
            wave: SourceWave::Dc,
            ac_v: 1.0,
        });
        c.add(Element::Diode {
            a: 1,
            b: 2,
            is_a: 1e-14,
            n: 1.0,
        });
        c.add(Element::Resistor {
            a: 2,
            b: GND,
            ohms: 1000.0,
        });
        c
    }

    fn assert_bit_identical(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{what}: unknown {i} is {x} (built-in) vs {y} (no hook)"
            );
        }
    }

    /// The same diode with a saturation current 1e8 times larger: a mod that
    /// models a different junction without touching the solver. It scales the
    /// built-in terminal currents, so it is zero at zero bias and exponential
    /// forward, exactly like the model it wraps.
    struct StrongDiode;

    impl DeviceStampHook for StrongDiode {
        fn name(&self) -> &str {
            "test.strong-diode"
        }
        fn device_currents(&self, p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            assert_eq!(p.kind, DeviceKind::Diode);
            assert_eq!(p.terminals.len(), 2);
            assert_eq!(p.terminal_voltages.len(), 2);
            assert_eq!(p.builtin_currents_a.len(), 2);
            let scaled: Vec<f64> = p.builtin_currents_a.iter().map(|i| i * 1e8).collect();
            Ok(DeviceEdit {
                currents_a: Some(scaled),
            })
        }
    }

    /// Returns the built-in numbers unchanged: a wrap that changes nothing must
    /// reproduce the unmodded solve to the last bit.
    struct PassthroughDiode;

    impl DeviceStampHook for PassthroughDiode {
        fn name(&self) -> &str {
            "test.passthrough"
        }
        fn device_currents(&self, p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            Ok(DeviceEdit {
                currents_a: Some(p.builtin_currents_a.to_vec()),
            })
        }
    }

    /// An edit with no currents at all: the built-in law runs. This is the
    /// "the hook said use the built-in" answer, and it must be the same bytes as
    /// no hook at all.
    struct NoEdit;

    impl DeviceStampHook for NoEdit {
        fn name(&self) -> &str {
            "test.no-edit"
        }
        fn device_currents(&self, _p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            Ok(DeviceEdit::default())
        }
    }

    struct WrongLength;

    impl DeviceStampHook for WrongLength {
        fn name(&self) -> &str {
            "test.wrong-length"
        }
        fn device_currents(&self, _p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            Ok(DeviceEdit {
                currents_a: Some(vec![0.0]),
            })
        }
    }

    struct NotFinite;

    impl DeviceStampHook for NotFinite {
        fn name(&self) -> &str {
            "test.nan"
        }
        fn device_currents(&self, _p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            Ok(DeviceEdit {
                currents_a: Some(vec![f64::NAN, 0.0]),
            })
        }
    }

    struct Refuses;

    impl DeviceStampHook for Refuses {
        fn name(&self) -> &str {
            "test.refuses"
        }
        fn device_currents(&self, _p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            Err(DeviceHookError::refused(
                "test.refuses",
                "this junction model is only defined above 0.3 V",
            ))
        }
    }

    #[test]
    fn no_hook_is_the_old_solve_bit_for_bit() {
        let c = diode_circuit();
        assert_bit_identical(
            &c.dc_operating_point().unwrap(),
            &c.dc_operating_point_with_hooks(None).unwrap(),
            "dc",
        );
        let freqs = [10.0, 1_000.0, 1_000_000.0];
        let old = c.ac_sweep(&freqs).unwrap();
        let new = c.ac_sweep_with_hooks(&freqs, None).unwrap();
        for (i, (a, b)) in old.iter().zip(&new).enumerate() {
            for (j, ((re_a, im_a), (re_b, im_b))) in a.iter().zip(b).enumerate() {
                assert_eq!(re_a.to_bits(), re_b.to_bits(), "ac f={i} node {j} re");
                assert_eq!(im_a.to_bits(), im_b.to_bits(), "ac f={i} node {j} im");
            }
        }
        let (t_old, s_old) = c
            .run_transient(5e-3, 1e-5, Integration::Trapezoidal)
            .unwrap();
        let (t_new, s_new) = c
            .run_transient_with_hooks(5e-3, 1e-5, Integration::Trapezoidal, None)
            .unwrap();
        assert_bit_identical(&t_old, &t_new, "transient time");
        assert_eq!(s_old.len(), s_new.len(), "transient step count");
        for (i, (a, b)) in s_old.iter().zip(&s_new).enumerate() {
            assert_bit_identical(a, b, &format!("transient step {i}"));
        }
    }

    #[test]
    fn a_hook_that_edits_nothing_reproduces_the_built_in_solve() {
        let c = diode_circuit();
        let base = c.dc_operating_point().unwrap();
        let passed = c
            .dc_operating_point_with_hooks(Some(&PassthroughDiode))
            .unwrap();
        let empty = c.dc_operating_point_with_hooks(Some(&NoEdit)).unwrap();
        assert_bit_identical(&base, &passed, "passthrough");
        assert_bit_identical(&base, &empty, "no edit");
    }

    /// Shunt divider: 5 V through 1 k into node 2, with the diode from node 2 to
    /// ground. Here the diode *is* the AC load, so its small-signal conductance
    /// is the whole answer — unlike the series-rectifier circuit above, where
    /// the load resistor sets the current and a conductance change is invisible.
    fn shunt_diode_circuit() -> Circuit {
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource {
            a: 1,
            b: GND,
            dc_v: 5.0,
            wave: SourceWave::Dc,
            ac_v: 1.0,
        });
        c.add(Element::Resistor {
            a: 1,
            b: 2,
            ohms: 1000.0,
        });
        c.add(Element::Diode {
            a: 2,
            b: GND,
            is_a: 1e-14,
            n: 1.0,
        });
        c
    }

    /// The same shunt divider with the diode replaced by the linear element the
    /// hook below computes: a 50 ohm conductor to ground.
    fn equivalent_resistor_circuit() -> Circuit {
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource {
            a: 1,
            b: GND,
            dc_v: 5.0,
            wave: SourceWave::Dc,
            ac_v: 1.0,
        });
        c.add(Element::Resistor {
            a: 1,
            b: 2,
            ohms: 1000.0,
        });
        c.add(Element::Resistor {
            a: 2,
            b: GND,
            ohms: 50.0,
        });
        c
    }

    /// A "diode" that is a 50 ohm conductor when forward and open when reverse.
    /// Deliberately a law the crate has no built-in element for (a one-sided
    /// resistor), so the only way its answer can match the equivalent element is
    /// through the hook.
    struct FiftyOhmDiode;

    impl DeviceStampHook for FiftyOhmDiode {
        fn name(&self) -> &str {
            "test.50-ohm-diode"
        }
        fn device_currents(&self, p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
            let vd = p.terminal_voltages[0] - p.terminal_voltages[1];
            let i = if vd >= 0.0 { vd / 50.0 } else { 0.0 };
            let i = require_finite(self.name(), "currents_a", i)?;
            Ok(DeviceEdit {
                currents_a: Some(vec![i, -i]),
            })
        }
    }

    /// The strongest statement available about the seam: a hook's law must
    /// produce **exactly** the circuit the built-in elements would produce with
    /// that law. The DC operating point and the AC small-signal are both folded
    /// into one assertion, so a hook that is stamped into the residual but not
    /// the Jacobian (or the conductance) cannot pass.
    #[test]
    fn a_hooked_law_matches_the_same_law_built_from_built_in_elements() {
        let hooked_circuit = shunt_diode_circuit();
        let reference = equivalent_resistor_circuit();

        let hooked = hooked_circuit
            .dc_operating_point_with_hooks(Some(&FiftyOhmDiode))
            .unwrap();
        let builtin = reference.dc_operating_point().unwrap();
        let v2_hooked = hooked_circuit.node_voltage(&hooked, 2);
        let v2_reference = reference.node_voltage(&builtin, 2);
        assert!(
            (v2_hooked - v2_reference).abs() < 1e-9,
            "the hooked law must solve the same DC point as the built-in element \
             with that law: {v2_hooked} vs {v2_reference}"
        );

        // And it really is a different circuit from the unmodded one, so the
        // equality above is not the built-in law quietly running twice.
        let unmodded = hooked_circuit.dc_operating_point().unwrap();
        let v2_unmodded = hooked_circuit.node_voltage(&unmodded, 2);
        assert!(
            (v2_hooked - v2_unmodded).abs() > 0.2,
            "the hook must actually change the solve: {v2_unmodded} -> {v2_hooked}"
        );

        let freqs = [10.0, 1_000.0, 100_000.0];
        let ac_hooked = hooked_circuit
            .ac_sweep_with_hooks(&freqs, Some(&FiftyOhmDiode))
            .unwrap();
        let ac_reference = reference.ac_sweep(&freqs).unwrap();
        for (fi, (h, r)) in ac_hooked.iter().zip(&ac_reference).enumerate() {
            for (ni, ((hr, hi), (rr, ri))) in h.iter().zip(r).enumerate() {
                assert!(
                    (hr - rr).abs() < 1e-9 && (hi - ri).abs() < 1e-9,
                    "the hooked small-signal must be the derivative of the same law: \
                     f={} unknown {ni} is ({hr}, {hi}) vs ({rr}, {ri})",
                    freqs[fi]
                );
            }
        }
    }

    #[test]
    fn the_hook_also_runs_inside_the_transient() {
        let c = diode_circuit();
        let (_, base) = c
            .run_transient(2e-3, 1e-5, Integration::Trapezoidal)
            .unwrap();
        let (_, hooked) = c
            .run_transient_with_hooks(2e-3, 1e-5, Integration::Trapezoidal, Some(&StrongDiode))
            .unwrap();
        let last_base = c.node_voltage(base.last().unwrap(), 2);
        let last_hook = c.node_voltage(hooked.last().unwrap(), 2);
        assert!(
            (last_hook - last_base).abs() > 0.1,
            "the transient must see the modded law: {last_base} -> {last_hook}"
        );
    }

    #[test]
    fn a_wrong_length_stamp_is_refused_with_both_counts() {
        let c = diode_circuit();
        let err = c
            .dc_operating_point_with_hooks(Some(&WrongLength))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CircuitError::Hook(DeviceHookError::WrongLength {
                    got: 1,
                    want: 2,
                    ..
                })
            ),
            "{err}"
        );
        assert!(err.to_string().contains("test.wrong-length"), "{err}");
    }

    #[test]
    fn a_non_finite_stamp_is_refused_before_it_reaches_the_matrix() {
        let c = diode_circuit();
        let err = c
            .dc_operating_point_with_hooks(Some(&NotFinite))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CircuitError::Hook(DeviceHookError::BadValue {
                    field: "currents_a",
                    ..
                })
            ),
            "{err}"
        );
        assert!(err.to_string().contains("test.nan"), "{err}");
    }

    #[test]
    fn a_refusal_stops_the_solve_naming_the_hook() {
        let c = diode_circuit();
        let err = c
            .dc_operating_point_with_hooks(Some(&Refuses))
            .unwrap_err();
        assert!(
            matches!(err, CircuitError::Hook(DeviceHookError::Refused { .. })),
            "{err}"
        );
        assert!(err.to_string().contains("test.refuses"), "{err}");
        // The transient path refuses the same way rather than silently
        // continuing on the built-in law.
        let err = c
            .run_transient_with_hooks(1e-3, 1e-5, Integration::Trapezoidal, Some(&Refuses))
            .unwrap_err();
        assert!(err.to_string().contains("test.refuses"), "{err}");
    }

    #[test]
    fn a_linear_circuit_never_calls_the_hook() {
        /// Panics if it is ever asked about a device: a resistor has no current
        /// law to replace, so the hook must not be offered one.
        struct NeverAsked;
        impl DeviceStampHook for NeverAsked {
            fn name(&self) -> &str {
                "test.never-asked"
            }
            fn device_currents(&self, _p: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError> {
                panic!("a linear circuit must not consult the device hook")
            }
        }
        let mut c = Circuit::new(3);
        c.add(Element::VoltageSource {
            a: 1,
            b: GND,
            dc_v: 12.0,
            wave: SourceWave::Dc,
            ac_v: 1.0,
        });
        c.add(Element::Resistor {
            a: 1,
            b: 2,
            ohms: 1000.0,
        });
        c.add(Element::Resistor {
            a: 2,
            b: GND,
            ohms: 2000.0,
        });
        let x = c
            .dc_operating_point_with_hooks(Some(&NeverAsked))
            .expect("a linear divider solves with a hook attached");
        assert!((c.node_voltage(&x, 2) - 8.0).abs() < 1e-9);
    }
}