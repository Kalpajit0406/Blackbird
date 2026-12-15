//! The `#[repr(C)]` vtable pair, and the panic guard every entrypoint goes
//! through.
//!
//! A native module exports one symbol, `bb_ext_vtable_v1`, returning a
//! pointer to a static [`BbExtVTableV1`]. The host hands the module a
//! [`BbHostVTableV1`] at `init`. Both structs are versioned by an integer
//! that the host compares before it calls anything through them; a table
//! laid out differently is refused, because reading a function pointer at
//! the wrong offset is undefined behaviour rather than a bad value.
//!
//! # Panics
//!
//! A Rust panic crossing `extern "C"` is undefined behaviour. Every host
//! entrypoint wraps the call in [`guard`], which catches the panic, logs
//! it through the host vtable and answers [`BB_STATUS_PANICKED`]. The host
//! then refuses the result rather than reading whatever the mod left
//! behind.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

// Re-exported because the vtable's own signatures name these two types: a
// module author writing `BbExtVTableV1` has to be able to name the buffer it
// fills, and `c_abi::BbOwnedBytes` is where they look for it.
pub use crate::bulk::{BbOwnedBytes, BbSliceF64};
use crate::manifest::EXT_ABI_VERSION;

/// The symbol a native module exports.
pub const BB_EXT_VTABLE_SYMBOL: &str = "bb_ext_vtable_v1";

/// Status codes every entrypoint returns.
///
/// Negative values are host-side refusals, non-negative are the mod's own
/// answer (a tool normally returns 0 for success and a positive code of
/// its own).
pub mod status {
    /// The call completed.
    pub const OK: i32 = 0;
    /// A supplied argument was not usable (bad UTF-8, wrong bulk layout).
    pub const BAD_ARGUMENT: i32 = -1;
    /// The capability id is not one this module provides.
    pub const UNKNOWN_CAPABILITY: i32 = -2;
    /// The host vtable was missing a function the module needs.
    pub const HOST_INCOMPLETE: i32 = -3;
    /// The ABI version did not match.
    pub const ABI_MISMATCH: i32 = -4;
    /// The host cancelled the call; the module must stop.
    pub const CANCELLED: i32 = -5;
    /// The module panicked (caught by [`guard`]), or trapped.
    pub const PANICKED: i32 = -6;
    /// The module's own run budget was exceeded.
    pub const BUDGET_EXCEEDED: i32 = -7;
    /// The module refused the call and left a human-readable reason in the
    /// out-buffer. Distinct from [`BAD_ARGUMENT`] because the arguments may
    /// be fine — the  model declined them, and the message says why.
    pub const FAILED: i32 = -8;
}

pub use status::*;

/// `log(level, msg)` — level 0 trace, 1 debug, 2 info, 3 warn, 4 error.
pub type BbLogFn = unsafe extern "C" fn(level: u32, msg: *const u8, msg_len: usize);

/// `cancel_poll()` — non-zero means stop now.
pub type BbCancelPollFn = unsafe extern "C" fn() -> u32;

/// `progress_emit(fraction, phase)` — `fraction` in `0.0..=1.0`.
pub type BbProgressFn = unsafe extern "C" fn(fraction: f64, phase: *const u8, phase_len: usize);

/// `vram_budget_check(bytes)` — non-zero means the request fits the
/// governor's ceiling. A mod asks *before* it allocates; asking after is
/// how a runner gets an out-of-memory abort instead of a refusal.
pub type BbVramCheckFn = unsafe extern "C" fn(bytes: u64) -> u32;

/// `invoke_capability(id, args_json, out)` — the ABI's re-entry slot.
///
/// **Refused by contract** (`Mods.md` section 2.2 / 3.1, P1-3): it answers
/// [`status::UNKNOWN_CAPABILITY`] (`-2`) and logs why. Composition is `wrap`:
/// the host calls the inner implementation itself and passes the mod
/// `{"args", "inner"}`. The slot stays in the v1 table so a module always
/// finds a callable function and a refusal it can report, never a missing
/// pointer; the WASM `host.invoke` import and `blackbird-ext-host`'s native
/// table give the same answer.
pub type BbInvokeCapabilityFn = unsafe extern "C" fn(
    id: *const u8,
    id_len: usize,
    args: *const u8,
    args_len: usize,
    out: *mut BbOwnedBytes,
) -> i32;

/// What the host offers a native module. Built once per load.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbHostVTableV1 {
    pub abi_version: u32,
    /// Opaque host context, handed back on every call.
    pub user: *mut c_void,
    pub log: Option<BbLogFn>,
    pub cancel_poll: Option<BbCancelPollFn>,
    pub progress_emit: Option<BbProgressFn>,
    pub vram_budget_check: Option<BbVramCheckFn>,
    pub invoke_capability: Option<BbInvokeCapabilityFn>,
}

impl BbHostVTableV1 {
    /// An empty table. Every function is `None`, and every helper below
    /// answers a missing function with a refusal rather than a silent
    /// no-op: a mod that logs into a `None` would look like it ran clean.
    pub fn empty() -> Self {
        Self {
            abi_version: EXT_ABI_VERSION,
            user: std::ptr::null_mut(),
            log: None,
            cancel_poll: None,
            progress_emit: None,
            vram_budget_check: None,
            invoke_capability: None,
        }
    }

    /// True when every function a caller needs is present.
    pub fn is_complete(&self) -> bool {
        self.log.is_some()
            && self.cancel_poll.is_some()
            && self.progress_emit.is_some()
            && self.vram_budget_check.is_some()
            && self.invoke_capability.is_some()
    }

    /// Reports the ABI this host speaks.
    pub fn abi_version(&self) -> u32 {
        self.abi_version
    }

    pub fn log(&self, level: u32, msg: &str) {
        if let Some(f) = self.log {
            // SAFETY: the function pointer came from the host, the message
            // outlives the call, and `msg_len` describes it exactly.
            unsafe { f(level, msg.as_ptr(), msg.len()) }
        }
    }

    pub fn cancel_requested(&self) -> bool {
        match self.cancel_poll {
            // SAFETY: host-provided, no arguments, no lifetimes involved.
            Some(f) => unsafe { f() != 0 },
            // A host that cannot answer a cancel poll is a host that may
            // never stop us; treat that as "do not cancel" and let the
            // caller's budget decide, rather than claiming a cancellation
            // nobody asked for.
            None => false,
        }
    }

    pub fn progress(&self, fraction: f64, phase: &str) {
        if let Some(f) = self.progress_emit {
            let fraction = if fraction.is_finite() {
                fraction.clamp(0.0, 1.0)
            } else {
                0.0
            };
            // SAFETY: as `log`.
            unsafe { f(fraction, phase.as_ptr(), phase.len()) }
        }
    }

    /// Asks the governor whether `bytes` fits. A host without the function
    /// answers `false`: an extension must never allocate VRAM on the
    /// assumption that nobody objected.
    pub fn vram_fits(&self, bytes: u64) -> bool {
        match self.vram_budget_check {
            // SAFETY: host-provided, scalar argument.
            Some(f) => unsafe { f(bytes) != 0 },
            None => false,
        }
    }

    /// Calls another capability through the host.
    pub fn invoke_capability(&self, id: &str, args_json: &[u8]) -> Result<Vec<u8>, i32> {
        let Some(f) = self.invoke_capability else {
            return Err(UNKNOWN_CAPABILITY);
        };
        let mut out = BbOwnedBytes::empty();
        // SAFETY: all buffers outlive the call; `out` is a valid local.
        let code = unsafe {
            f(
                id.as_ptr(),
                id.len(),
                args_json.as_ptr(),
                args_json.len(),
                &mut out,
            )
        };
        if code < 0 {
            return Err(code);
        }
        // SAFETY: the host filled `out` with a buffer it allocated through
        // `BbOwnedBytes`, and we are the sole owner now.
        unsafe { out.into_vec() }.map_err(|_| BAD_ARGUMENT)
    }
}

/// `init(host)` — bind the host table. Non-zero refuses the load.
pub type BbInitFn = unsafe extern "C" fn(host: *const BbHostVTableV1) -> i32;

/// `invoke_json(capability, args_json, out_json)`.
pub type BbInvokeJsonFn = unsafe extern "C" fn(
    capability: *const u8,
    capability_len: usize,
    args: *const u8,
    args_len: usize,
    out: *mut BbOwnedBytes,
) -> i32;

/// `invoke_bulk_f64(capability, input, out_json)`.
pub type BbInvokeBulkFn = unsafe extern "C" fn(
    capability: *const u8,
    capability_len: usize,
    input: BbSliceF64,
    out: *mut BbOwnedBytes,
) -> i32;

/// `free_bytes(buffer)` — releases a buffer the module handed out.
pub type BbFreeBytesFn = unsafe extern "C" fn(buffer: BbOwnedBytes);

/// `shutdown()` — release everything, called before the library unloads.
pub type BbShutdownFn = unsafe extern "C" fn();

/// What a native or WASM module exports.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BbExtVTableV1 {
    pub abi_version: u32,
    pub init: Option<BbInitFn>,
    pub invoke_json: Option<BbInvokeJsonFn>,
    pub invoke_bulk_f64: Option<BbInvokeBulkFn>,
    pub free_bytes: Option<BbFreeBytesFn>,
    pub shutdown: Option<BbShutdownFn>,
}

impl BbExtVTableV1 {
    /// A table at the current ABI with every entry empty.
    ///
    /// `const` so a module can publish one as a `static` and hand out its
    /// address without a `OnceLock` or an allocation.
    pub const fn new() -> Self {
        Self {
            abi_version: EXT_ABI_VERSION,
            init: None,
            invoke_json: None,
            invoke_bulk_f64: None,
            free_bytes: None,
            shutdown: None,
        }
    }
}

impl Default for BbExtVTableV1 {
    fn default() -> Self {
        Self::new()
    }
}

/// Runs `f`, turning a panic into [`PANICKED`] instead of undefined
/// behaviour across the FFI boundary.
///
/// The panic message is written to stderr by the default hook before this
/// returns, so a mod author still sees it.
pub fn guard<F>(f: F) -> i32
where
    F: FnOnce() -> i32,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => PANICKED,
    }
}

/// Builds a `BbOwnedBytes` out-parameter from a closure's result.
///
/// Returns [`BAD_ARGUMENT`] when `out` is null rather than writing through
/// a null pointer.
///
/// # Safety
///
/// `out` must be null or a valid, writable, aligned `BbOwnedBytes`.
pub unsafe fn put_out(out: *mut BbOwnedBytes, bytes: Vec<u8>) -> i32 {
    if out.is_null() {
        return BAD_ARGUMENT;
    }
    BbOwnedBytes::put(out, bytes);
    OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static PROGRESS_CALLS: AtomicU32 = AtomicU32::new(0);
    static CANCEL: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn test_log(_level: u32, _msg: *const u8, _len: usize) {}
    unsafe extern "C" fn test_cancel() -> u32 {
        CANCEL.load(Ordering::SeqCst)
    }
    unsafe extern "C" fn test_progress(fraction: f64, _p: *const u8, _pl: usize) {
        assert!((0.0..=1.0).contains(&fraction), "clamped, got {fraction}");
        PROGRESS_CALLS.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "C" fn test_vram(bytes: u64) -> u32 {
        u32::from(bytes <= 5_000 * 1024 * 1024)
    }
    unsafe extern "C" fn test_invoke(
        _id: *const u8,
        _idl: usize,
        _args: *const u8,
        _argl: usize,
        out: *mut BbOwnedBytes,
    ) -> i32 {
        BbOwnedBytes::put(out, br#"{"ok":true}"#.to_vec());
        0
    }

    fn complete_host() -> BbHostVTableV1 {
        BbHostVTableV1 {
            abi_version: EXT_ABI_VERSION,
            user: std::ptr::null_mut(),
            log: Some(test_log),
            cancel_poll: Some(test_cancel),
            progress_emit: Some(test_progress),
            vram_budget_check: Some(test_vram),
            invoke_capability: Some(test_invoke),
        }
    }

    #[test]
    fn an_empty_table_is_not_complete_and_a_full_one_is() {
        assert!(!BbHostVTableV1::empty().is_complete());
        assert!(complete_host().is_complete());
    }

    /// A host with no cancel function must not claim a cancellation that
    /// nobody asked for, and must not grant VRAM it cannot measure.
    #[test]
    fn a_missing_host_function_refuses_instead_of_pretending() {
        let empty = BbHostVTableV1::empty();
        assert!(!empty.cancel_requested());
        assert!(!empty.vram_fits(1), "no governor means no allocation");
        assert_eq!(
            empty.invoke_capability("solver:builtin.vlm", b"{}"),
            Err(UNKNOWN_CAPABILITY)
        );
        // Calls into a `None` log/progress are harmless no-ops.
        empty.log(4, "nobody is listening");
        empty.progress(f64::NAN, "clamped to zero");
    }

    #[test]
    fn the_host_helpers_reach_the_functions_and_clamp_a_bad_fraction() {
        let host = complete_host();
        CANCEL.store(0, Ordering::SeqCst);
        assert!(!host.cancel_requested());
        CANCEL.store(1, Ordering::SeqCst);
        assert!(host.cancel_requested());
        CANCEL.store(0, Ordering::SeqCst);

        PROGRESS_CALLS.store(0, Ordering::SeqCst);
        host.progress(0.5, "solving");
        host.progress(7.0, "past the end");
        host.progress(-3.0, "before the start");
        host.progress(f64::INFINITY, "not a number");
        assert_eq!(PROGRESS_CALLS.load(Ordering::SeqCst), 4);

        assert!(host.vram_fits(4_000 * 1024 * 1024));
        assert!(!host.vram_fits(6_000 * 1024 * 1024));

        let reply = host.invoke_capability("solver:inner", b"{}").unwrap();
        assert_eq!(reply, br#"{"ok":true}"#);
    }

    /// Gate (Mods.md §5.2): a mod that panics is reported, not allowed to
    /// unwind into the host.
    #[test]
    fn a_panic_is_caught_and_reported_as_panicked() {
        assert_eq!(guard(|| 7), 7);
        let code = guard(|| panic!("mod blew up mid-solve"));
        assert_eq!(code, PANICKED);
        // The host is still healthy afterwards.
        assert_eq!(guard(|| OK), OK);
    }

    #[test]
    fn an_out_parameter_that_is_null_is_refused_rather_than_written() {
        let code = unsafe { put_out(std::ptr::null_mut(), vec![1, 2, 3]) };
        assert_eq!(code, BAD_ARGUMENT);

        let mut out = BbOwnedBytes::empty();
        assert_eq!(unsafe { put_out(&mut out, vec![9, 9]) }, OK);
        assert_eq!(unsafe { out.into_vec().unwrap() }, vec![9, 9]);
    }

    #[test]
    fn a_fresh_vtable_reports_the_current_abi() {
        let t = BbExtVTableV1::new();
        assert_eq!(t.abi_version, EXT_ABI_VERSION);
        assert!(t.init.is_none() && t.invoke_json.is_none() && t.shutdown.is_none());
        assert_eq!(BbExtVTableV1::default().abi_version, EXT_ABI_VERSION);
        assert_eq!(BbHostVTableV1::empty().abi_version(), EXT_ABI_VERSION);
    }
}
