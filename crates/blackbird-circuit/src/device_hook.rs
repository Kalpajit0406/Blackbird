//! Typed hooks into the middle of a circuit solve.
//!
//! # Why this exists
//!
//! Every nonlinear device in this crate is one function: the terminal currents
//! it carries as a function of the node voltages (`Circuit::device_currents`).
//! The Newton loop differentiates that function numerically and the AC sweep
//! differentiates it at the operating point, so **one** replacement of the
//! current law gives a mod both a correct Newton Jacobian and a correct
//! small-signal conductance — which is exactly what "a device stamp" means.
//!
//! A whole-solver extension replaces an answer; this edits one device inside a
//! circuit. A mod that carries a better diode (series resistance, a real reverse
//! breakdown, temperature dependence) returns the terminal currents its model
//! produces and gets the rest of the solver — KCL assembly, Newton damping, the
//! transient companion models, the AC linearisation — unchanged.
//!
//! # The rules
//!
//! * **`Result`, never a silent fall back.** A hook that cannot answer returns
//!   [`DeviceHookError`] and the solve stops naming the hook. There is no
//!   `unwrap_or(builtin)`: "the hook failed" and "the hook said use the built-in"
//!   are different answers.
//! * **Non-finite is refused at the seam.** Every returned current passes the
//!   finite check before it is stamped, so a `NaN` cannot reach the matrix and
//!   turn into a singular solve that reads like "no operating point exists".
//! * **A hook sees what the solver computed.** [`DevicePoint`] carries the
//!   built-in terminal currents beside the voltages, so a wrap can adjust the
//!   built-in law instead of re-deriving it.
//! * **No hook is byte-identical.** The old entry points (`dc_operating_point`,
//!   `transient_step`, `run_transient`, `ac_sweep`) call the new ones with no
//!   hook, and the numbers are the same to the last bit (pinned by
//!   `no_hook_is_the_old_solve_bit_for_bit`).
//!
//! # Terminals
//!
//! The hook is given the device's terminals in a fixed order and returns one
//! current per terminal in that same order, **positive entering the device**
//! (the convention a stamping routine uses for a device's own KCL row):
//!
//! | Device | Terminals, in order |
//! |---|---|
//! | `Diode` | `[anode, cathode]` |
//! | `BjtNpn` / `BjtPnp` | `[collector, base, emitter]` |
//! | `MosfetN` / `MosfetP` | `[drain, gate, source]` |
//!
//! A terminal the built-in model does not drive (a MOSFET gate) is present with
//! a built-in current of exactly `0.0`, so a mod that models gate leakage can.

use crate::NodeId;
use thiserror::Error;

/// The nonlinear device kinds a [`DeviceStampHook`] is asked about.
///
/// A device the crate treats as linear (a resistor, a source, an ideal op-amp
/// macromodel) is never offered to a hook: its stamp is a constant conductance
/// or a fixed branch row, not a current law a hook could replace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Diode,
    BjtNpn,
    BjtPnp,
    MosfetN,
    MosfetP,
}

impl DeviceKind {
    /// The one spelling the hook and any report use.
    pub fn name(self) -> &'static str {
        match self {
            DeviceKind::Diode => "diode",
            DeviceKind::BjtNpn => "bjt_npn",
            DeviceKind::BjtPnp => "bjt_pnp",
            DeviceKind::MosfetN => "mosfet_n",
            DeviceKind::MosfetP => "mosfet_p",
        }
    }

    /// Number of terminals this kind presents to the hook.
    pub fn terminal_count(self) -> usize {
        match self {
            DeviceKind::Diode => 2,
            DeviceKind::BjtNpn | DeviceKind::BjtPnp => 3,
            DeviceKind::MosfetN | DeviceKind::MosfetP => 3,
        }
    }
}

/// One nonlinear device, as the solver sees it at the current voltage guess.
#[derive(Debug, Clone, Copy)]
pub struct DevicePoint<'a> {
    /// Position of the device in `Circuit::elements`, so a report can name it.
    pub element_index: usize,
    pub kind: DeviceKind,
    /// The device's terminals, in the fixed order documented on this module.
    /// One entry in each of the slices below per terminal, in this same order.
    pub terminals: &'a [NodeId],
    /// Node voltage at each terminal, volts.
    pub terminal_voltages: &'a [f64],
    /// The terminal currents the built-in model carries right now, amperes,
    /// positive entering the device. A wrap adjusts these instead of
    /// re-deriving the model.
    pub builtin_currents_a: &'a [f64],
}

/// What a [`DeviceStampHook`] wants the device to carry. `None` keeps the
/// built-in law.
#[derive(Debug, Clone, Default)]
pub struct DeviceEdit {
    /// Replacement terminal currents, amperes, positive entering the device, one
    /// finite entry per terminal in `DevicePoint::terminals` order.
    pub currents_a: Option<Vec<f64>>,
}

impl DeviceEdit {
    /// True when the edit changes nothing.
    pub fn is_empty(&self) -> bool {
        self.currents_a.is_none()
    }
}

/// A device hook refused to answer, or answered with something the solver cannot
/// stamp.
///
/// One type for the hook so a caller has one thing to match on and one spelling
/// to report. `hook` is the hook's own [`DeviceStampHook::name`] value, so a
/// message never says "a hook failed" without saying which device law it was.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DeviceHookError {
    #[error("device hook `{hook}` refused the stamp: {reason}")]
    Refused { hook: String, reason: String },
    #[error("device hook `{hook}` returned {field} = {value}, which is not usable: {reason}")]
    BadValue {
        hook: String,
        field: &'static str,
        value: f64,
        reason: String,
    },
    #[error(
        "device hook `{hook}` returned {got} terminal currents; this device has {want} terminals"
    )]
    WrongLength {
        hook: String,
        got: usize,
        want: usize,
    },
}

impl DeviceHookError {
    /// A refusal with a stated reason.
    pub fn refused(hook: &str, reason: impl Into<String>) -> Self {
        Self::Refused {
            hook: hook.to_string(),
            reason: reason.into(),
        }
    }

    /// A returned number the solver cannot stamp.
    pub fn bad_value(
        hook: &str,
        field: &'static str,
        value: f64,
        reason: impl Into<String>,
    ) -> Self {
        Self::BadValue {
            hook: hook.to_string(),
            field,
            value,
            reason: reason.into(),
        }
    }
}

/// Refuses a non-finite hook output.
///
/// The one check every returned current goes through. `inf` is refused as well
/// as `NaN`: either makes the matrix singular in a way that reads as "no
/// operating point exists" rather than "the mod was broken".
pub fn require_finite(hook: &str, field: &'static str, value: f64) -> Result<f64, DeviceHookError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DeviceHookError::bad_value(
            hook,
            field,
            value,
            "a device hook must return a finite current; `inf`/`NaN` cannot be stamped into the \
             circuit matrix",
        ))
    }
}

/// Replaces the terminal-current law of one nonlinear device.
pub trait DeviceStampHook {
    /// Named in every error and in the run's hook note.
    fn name(&self) -> &str;

    fn device_currents(&self, point: &DevicePoint<'_>) -> Result<DeviceEdit, DeviceHookError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_non_finite_current_is_refused_naming_the_field() {
        let e = require_finite("test.nan", "currents_a", f64::NAN).unwrap_err();
        assert!(e.to_string().contains("test.nan"), "{e}");
        assert!(e.to_string().contains("currents_a"), "{e}");
        assert!(require_finite("t", "currents_a", f64::INFINITY).is_err());
        assert_eq!(require_finite("t", "currents_a", 0.0).unwrap(), 0.0);
    }

    #[test]
    fn terminal_counts_match_the_documented_orders() {
        assert_eq!(DeviceKind::Diode.terminal_count(), 2);
        assert_eq!(DeviceKind::BjtNpn.terminal_count(), 3);
        assert_eq!(DeviceKind::MosfetP.terminal_count(), 3);
        assert_eq!(DeviceKind::MosfetN.name(), "mosfet_n");
    }

    #[test]
    fn an_empty_edit_says_so() {
        assert!(DeviceEdit::default().is_empty());
        assert!(!DeviceEdit {
            currents_a: Some(vec![0.0]),
        }
        .is_empty());
    }
}
