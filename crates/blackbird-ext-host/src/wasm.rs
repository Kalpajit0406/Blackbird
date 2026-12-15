//! The `wasm` backend: a `.wasm` module run on an engine, behind one ABI.
//!
//! Two engines implement the same module ABI, the same host imports and the
//! same limits; only the engine changes:
//!
//! * `wasmi` — the pure-Rust interpreter and the **default** (`wasm-wasmi`,
//!   on by default). There is no C++ toolchain to install, no JIT to ask for
//!   executable pages, and the same module gives the same answer on every
//!   host — which matters for a simulator whose whole claim is reproducible
//!   numbers. The cost is speed: `wasmi` interprets, so a mod that wants to be
//!   a hot inner loop is better as `native`.
//! * `wasmtime` — the Cranelift JIT, selected by the `wasmtime-jit` Cargo
//!   feature (`--features wasmtime-jit`). It compiles a module once and runs
//!   it near-natively. Its engine lives in `wasm_jit.rs`, and the same six
//!   gates in `wasm_tests.rs` run against whichever engine the build selected.
//!
//! # The module ABI
//!
//! A mod exports:
//!
//! | export | signature | meaning |
//! |---|---|---|
//! | `memory` | memory | the module's linear memory |
//! | `bb_alloc` | `(i32) -> i32` | allocate `n` bytes, return the offset |
//! | `bb_invoke` | `(i32,i32,i32,i32,i32) -> i32` | `(cap_ptr, cap_len, args_ptr, args_len, out_ptr)` |
//!
//! `out_ptr` points at eight bytes the module writes: a little-endian
//! `u32` offset and a `u32` length of its answer. The status code is
//! [`blackbird_ext_abi::c_abi::status`] — `0` for success, negative for a
//! refusal.
//!
//! It may import from `"host"`:
//!
//! | import | signature |
//! |---|---|
//! | `log` | `(i32 level, i32 ptr, i32 len)` |
//! | `progress` | `(f64 fraction, i32 ptr, i32 len)` |
//! | `cancel_poll` | `() -> i32` |
//! | `vram_check` | `(i64 bytes) -> i32` |
//! | `invoke` | `(i32,i32,i32,i32,i32) -> i32` — answers `-2`, see `native` |
//! | `sum_f64` | `(i32 ptr, i32 len) -> f64` — sums a field in the module's memory |
//! | `fill_f64` | `(i32 ptr, i32 len, f64 first) -> i32` — writes `first + i` |
//!
//! # Limits
//!
//! Fuel meters execution, so an infinite loop stops at the call's budget
//! instead of hanging the host; linear memory is capped by
//! `memory_budget_mb` (default [`crate::DEFAULT_MEMORY_BUDGET_MB`]) through
//! `StoreLimits`, so a module cannot `memory.grow` its way past its
//! allowance. A trap — out of fuel, unreachable, a bad memory access — is
//! caught and reported with the trap's own message, and the store is left
//! usable so the next call answers normally.

/// Fuel granted to one capability call.
///
/// `wasmi` meters at roughly one fuel unit per instruction; `wasmtime`
/// charges per operator with the same intent. Two billion is far more than
/// any bounded mod needs and still stops a runaway loop in a few seconds —
/// the point is that it *stops*, with a message, rather than freezing a
/// `blackbird run`.
pub const WASM_FUEL_PER_CALL: u64 = 2_000_000_000;

/// One WebAssembly linear-memory page, in bytes.
///
/// `Memory::size` answers pages; every budget, limit and reported figure in
/// this module and its trait is bytes, so the conversion lives in one named
/// constant instead of a `65536` at each call site.
pub const WASM_PAGE_BYTES: u64 = 65_536;

#[cfg(feature = "wasmtime-jit")]
#[path = "wasm_jit.rs"]
mod engine;

#[cfg(all(not(feature = "wasmtime-jit"), feature = "wasm-wasmi"))]
#[path = "wasm_wasmi.rs"]
mod engine;

#[cfg(any(feature = "wasmtime-jit", feature = "wasm-wasmi"))]
pub use engine::WasmBackend;

#[cfg(all(test, any(feature = "wasmtime-jit", feature = "wasm-wasmi")))]
#[path = "wasm_tests.rs"]
mod tests;
