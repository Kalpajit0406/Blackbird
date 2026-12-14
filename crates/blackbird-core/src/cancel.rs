//! Cooperative cancellation for long solves.
//!
//! A `CancelToken` is a shared flag a caller (the daemon queue, an MCP
//! `run.cancel`) sets and a solver polls at its iteration/step boundary.
//! Polling is the only honest mechanism here: Rust cannot kill a thread,
//! and a solver that never checks cannot be interrupted — which is why
//! every solver that honours the token names its polling point, and the
//! queue reports a `cancelling` state until the worker actually exits
//! rather than claiming the compute stopped the moment the flag was set.
//!
//! The token lives in `blackbird-core` so every solver crate and every
//! adapter share one type without a dependency cycle. Callers that never
//! cancel (the CLI, tests, `verify`) pass [`CancelToken::never`] — an
//! ordinary uncancelled token nobody holds a cancelling clone of — so
//! their behaviour is bit-for-bit the pre-token behaviour.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Shared cooperative-cancellation flag. Cloning shares the same flag:
/// cancelling any clone cancels for every holder.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    /// A fresh, uncancelled token. Keep a clone to cancel with.
    pub fn new() -> Self {
        Self::default()
    }

    /// A token that is never cancelled, for callers with no cancel path
    /// (CLI runs, verification gates). Same type, so solver entry points
    /// take one signature for both worlds.
    pub fn never() -> Self {
        Self::default()
    }

    /// Wraps an existing shared flag, e.g. the daemon queue's per-job
    /// cancel flag, so the queue and the solver poll the same bit.
    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self { flag }
    }

    /// Requests cancellation. Solvers observe it at their next polling
    /// point (an iteration or step boundary), not instantly.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelling_one_clone_cancels_every_holder() {
        let token = CancelToken::new();
        let solver_side = token.clone();
        assert!(!solver_side.is_cancelled());
        token.cancel();
        assert!(solver_side.is_cancelled());
        assert!(!CancelToken::never().is_cancelled());
    }
}
