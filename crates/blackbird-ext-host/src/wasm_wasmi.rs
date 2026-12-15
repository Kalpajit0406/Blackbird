//! The `wasm` backend: a `.wasm` module run by the `wasmi` interpreter.
//!
//! # Why `wasmi` is the default
//!
//! It is pure Rust. There is no C++ toolchain to install, no JIT to ask for
//! executable pages, and the same module gives the same answer on every
//! host — which matters for a simulator whose whole claim is reproducible
//! numbers. The cost is speed: `wasmi` interprets, so a mod that wants to be
//! a hot inner loop is better as `native`. The `wasmtime-jit` Cargo feature
//! selects the Cranelift engine in `wasm_jit.rs` instead; this file is that
//! default interpreter.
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

use std::path::Path;

use blackbird_ext_abi::c_abi::status;
use blackbird_ext_abi::{BbSliceF64, BbSliceMutF64, BackendKind, ExtensionManifest};
use wasmi::{Caller, Config, Engine, Extern, Instance, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TypedFunc};

use crate::registry::{ExtensionBackend, InvokeContext};
use crate::{ExtHostError, DEFAULT_MEMORY_BUDGET_MB};

use super::{WASM_FUEL_PER_CALL, WASM_PAGE_BYTES};

/// A cancel token pointer installed for one call.
///
/// # Why this is sound
///
/// `Store::limiter` requires its closure to be `Send + Sync`, which drags the
/// bound onto the store's data. A raw pointer is neither, but the token it
/// points at outlives the synchronous call that installed it and the store
/// never crosses a thread. The `unsafe impl`s below record that contract
/// once, in one place, instead of scattering it across the imports.
struct CancelPtr(*const blackbird_core::CancelToken);

// SAFETY: see the type's documentation. The pointer is installed by
// `WasmBackend::invoke`, used only from that same thread, and cleared before
// `invoke` returns.
unsafe impl Send for CancelPtr {}
// SAFETY: as `Send`.
unsafe impl Sync for CancelPtr {}

/// The store's data: limits plus what the host imports read during a call.
struct WasmState {
    limits: StoreLimits,
    cancel: CancelPtr,
    vram_limit_bytes: u64,
    logs: Vec<String>,
}

/// A loaded WASM module.
pub struct WasmBackend {
    ext_id: String,
    store: Store<WasmState>,
    memory: Memory,
    alloc: Option<TypedFunc<i32, i32>>,
    invoke: TypedFunc<(i32, i32, i32, i32, i32), i32>,
    fuel_per_call: u64,
}

impl std::fmt::Debug for WasmBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmBackend")
            .field("ext_id", &self.ext_id)
            .field("fuel_per_call", &self.fuel_per_call)
            .finish_non_exhaustive()
    }
}

impl WasmBackend {
    /// Replaces the per-call fuel budget.
    ///
    /// Test-only. A production backend always takes [`WASM_FUEL_PER_CALL`],
    /// but that budget is deliberately large (a real kernel may do real work),
    /// and a debug-built interpreter burns it slowly enough that proving the
    /// exhaustion path would take minutes. Setting a small budget here
    /// exercises the same code — the same `set_fuel`, the same trap, the same
    /// refusal naming the number — so a test proves the mechanism, not a
    /// shorter copy of it.
    #[cfg(test)]
    pub(super) fn with_fuel_budget(mut self, fuel: u64) -> Self {
        self.fuel_per_call = fuel;
        self
    }

    /// Reads one `f64` out of the module's memory. Test-only: it is how a gate
    /// observes a value the module *stored*, without asking the module to
    /// format a float into JSON (which would test the formatting, not the
    /// transfer).
    #[cfg(test)]
    pub(super) fn read_f64_at(&self, offset: usize) -> f64 {
        let mut buffer = [0u8; 8];
        self.memory
            .read(&self.store, offset, &mut buffer)
            .expect("the test reads a range the module owns");
        f64::from_le_bytes(buffer)
    }

    /// Reads one `i32` out of the module's memory. Test-only, as `read_f64_at`.
    #[cfg(test)]
    pub(super) fn read_i32_at(&self, offset: usize) -> i32 {
        let mut buffer = [0u8; 4];
        self.memory
            .read(&self.store, offset, &mut buffer)
            .expect("the test reads a range the module owns");
        i32::from_le_bytes(buffer)
    }

    pub fn load(
        manifest: &ExtensionManifest,
        entry: &Path,
        _cache_dir: &Path,
    ) -> Result<Self, ExtHostError> {
        let bad = |reason: String| ExtHostError::Backend {
            id: manifest.id.clone(),
            backend: "wasm".to_string(),
            reason,
        };
        let bytes = crate::read_bytes(entry)?;
        let mut config = Config::default();
        config.consume_fuel(true);
        let engine = Engine::new(&config);
        let module = Module::new(&engine, &bytes[..]).map_err(|e| {
            bad(format!(
                "{} is not a valid WebAssembly module: {e}",
                entry.display()
            ))
        })?;
        let budget_bytes = manifest
            .memory_budget_mb
            .unwrap_or(DEFAULT_MEMORY_BUDGET_MB)
            .saturating_mul(1024 * 1024);
        let limits = StoreLimitsBuilder::new()
            .memory_size(budget_bytes as usize)
            .build();
        let mut store = Store::new(
            &engine,
            WasmState {
                limits,
                cancel: CancelPtr(std::ptr::null()),
                vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
                logs: Vec::new(),
            },
        );
        store.limiter(|state| &mut state.limits);
        // `start` and active data segments are metered too: give
        // instantiation the per-call budget so a `start` function cannot run
        // unmetered at load; `invoke` resets the budget for each call.
        store
            .set_fuel(WASM_FUEL_PER_CALL)
            .map_err(|e| bad(format!("fuel metering is off: {e}")))?;

        let mut linker: Linker<WasmState> = Linker::new(&engine);
        linker
            .func_wrap(
                "host",
                "log",
                |mut caller: Caller<'_, WasmState>, level: i32, ptr: i32, len: i32| {
                    let text = read_caller(&caller, ptr, len);
                    let tag = match level {
                        0 => "trace",
                        1 => "debug",
                        2 => "info",
                        3 => "warn",
                        _ => "error",
                    };
                    caller
                        .data_mut()
                        .logs
                        .push(format!("{tag}: {}", String::from_utf8_lossy(&text)));
                },
            )
            .map_err(|e| bad(format!("could not provide `host.log`: {e}")))?;
        linker
            .func_wrap(
                "host",
                "progress",
                |mut caller: Caller<'_, WasmState>, fraction: f64, ptr: i32, len: i32| {
                    let phase = String::from_utf8_lossy(&read_caller(&caller, ptr, len)).to_string();
                    let fraction = if fraction.is_finite() {
                        fraction.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    caller
                        .data_mut()
                        .logs
                        .push(format!("progress: {:.1}% {phase}", fraction * 100.0));
                },
            )
            .map_err(|e| bad(format!("could not provide `host.progress`: {e}")))?;
        linker
            .func_wrap("host", "cancel_poll", |caller: Caller<'_, WasmState>| -> i32 {
                let ptr = caller.data().cancel.0;
                if ptr.is_null() {
                    return 0;
                }
                // SAFETY: installed for the duration of one call on this
                // thread; see `CancelPtr`.
                i32::from(unsafe { (*ptr).is_cancelled() })
            })
            .map_err(|e| bad(format!("could not provide `host.cancel_poll`: {e}")))?;
        linker
            .func_wrap(
                "host",
                "vram_check",
                |caller: Caller<'_, WasmState>, bytes: i64| -> i32 {
                    if bytes < 0 {
                        return 0;
                    }
                    i32::from((bytes as u64) <= caller.data().vram_limit_bytes)
                },
            )
            .map_err(|e| bad(format!("could not provide `host.vram_check`: {e}")))?;
        linker
            .func_wrap(
                "host",
                "invoke",
                |mut caller: Caller<'_, WasmState>,
                 id_ptr: i32,
                 id_len: i32,
                 _args_ptr: i32,
                 _args_len: i32,
                 _out_ptr: i32|
                 -> i32 {
                    let id = String::from_utf8_lossy(&read_caller(&caller, id_ptr, id_len)).to_string();
                    // Refused by contract (`Mods.md` section 2.2 / 3.1, P1-3):
                    // composition is `wrap`, not synchronous re-entry; the
                    // native host table's `invoke_capability` answers the same way.
                    caller.data_mut().logs.push(format!(
                        "warn: re-entry into `{id}` is not supported by this host; declare a \
                         `wrap` capability instead, and the host will pass `{{args, inner}}`"
                    ));
                    status::UNKNOWN_CAPABILITY
                },
            )
            .map_err(|e| bad(format!("could not provide `host.invoke`: {e}")))?;
        // Bulk `f64` transfer: the two imports below are the only place a mod's
        // linear memory is viewed as `f64` rather than bytes, and they are what
        // make a 100k-element field cheap. The view is built through the ABI's
        // own [`BbSliceF64`] / [`BbSliceMutF64`], so the alignment, length and
        // null checks are the ones a native mod gets, not a second copy with a
        // different opinion. A refused view is *reported* - a `NaN` return for
        // the read, `-1` for the write, plus a log line naming the reason - so
        // a module cannot mistake a refused range for a zero-length field.
        linker
            .func_wrap(
                "host",
                "sum_f64",
                |mut caller: Caller<'_, WasmState>, ptr: i32, len: i32| -> f64 {
                    match f64_view(&caller, ptr, len) {
                        Ok(values) => values.iter().sum(),
                        Err(reason) => {
                            caller
                                .data_mut()
                                .logs
                                .push(format!("error: host.sum_f64 refused: {reason}"));
                            f64::NAN
                        }
                    }
                },
            )
            .map_err(|e| bad(format!("could not provide `host.sum_f64`: {e}")))?;
        linker
            .func_wrap(
                "host",
                "fill_f64",
                |mut caller: Caller<'_, WasmState>,
                 ptr: i32,
                 len: i32,
                 first: f64|
                 -> i32 {
                    match f64_view_mut(&mut caller, ptr, len) {
                        Ok(values) => {
                            for (i, slot) in values.iter_mut().enumerate() {
                                *slot = first + i as f64;
                            }
                            values.len() as i32
                        }
                        Err(reason) => {
                            caller
                                .data_mut()
                                .logs
                                .push(format!("error: host.fill_f64 refused: {reason}"));
                            -1
                        }
                    }
                },
            )
            .map_err(|e| bad(format!("could not provide `host.fill_f64`: {e}")))?;

        // A Rust `std` crate built for `wasm32-wasip1` imports a small
        // surface of `wasi_snapshot_preview1` (environment size/get, fd_write,
        // proc_exit) even when the module only answers capabilities. The
        // host provides those calls with no host filesystem or environment:
        // the environment is empty, fd_write goes to the call's log, and
        // proc_exit is recorded rather than pretending the module can end the
        // host process. Everything outside this list is still an unknown
        // import and refused at instantiation.
        linker
            .func_wrap(
                "wasi_snapshot_preview1",
                "environ_get",
                |_caller: Caller<'_, WasmState>, _environ: i32, _buf: i32| -> i32 { 0 },
            )
            .map_err(|e| bad(format!("could not provide `wasi.environ_get`: {e}")))?;
        linker
            .func_wrap(
                "wasi_snapshot_preview1",
                "environ_sizes_get",
                |mut caller: Caller<'_, WasmState>, count_ptr: i32, size_ptr: i32| -> i32 {
                    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
                        return 21;
                    };
                    let zero = 0u32.to_le_bytes();
                    if memory.write(&mut caller, count_ptr as usize, &zero).is_err()
                        || memory.write(&mut caller, size_ptr as usize, &zero).is_err()
                    {
                        return 21;
                    }
                    0
                },
            )
            .map_err(|e| bad(format!("could not provide `wasi.environ_sizes_get`: {e}")))?;
        linker
            .func_wrap(
                "wasi_snapshot_preview1",
                "fd_write",
                |mut caller: Caller<'_, WasmState>,
                 _fd: i32,
                 iovs: i32,
                 iovs_len: i32,
                 nwritten: i32|
                 -> i32 {
                    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
                        return 21;
                    };
                    let mut total = 0u32;
                    let mut text = Vec::new();
                    for i in 0..iovs_len.max(0) {
                        let mut off = [0u8; 4];
                        let at = iovs as usize + i as usize * 8;
                        if memory.read(&caller, at, &mut off).is_err() {
                            return 21;
                        }
                        let ptr = u32::from_le_bytes(off);
                        if memory.read(&caller, at + 4, &mut off).is_err() {
                            return 21;
                        }
                        let len = u32::from_le_bytes(off);
                        if len > 0 && text.len() < 64 * 1024 {
                            let take = (len as usize).min(64 * 1024 - text.len());
                            let mut buf = vec![0u8; take];
                            if memory.read(&caller, ptr as usize, &mut buf).is_err() {
                                return 21;
                            }
                            text.extend_from_slice(&buf);
                        }
                        total = total.saturating_add(len);
                    }
                    if memory
                        .write(&mut caller, nwritten as usize, &total.to_le_bytes())
                        .is_err()
                    {
                        return 21;
                    }
                    if !text.is_empty() {
                        caller.data_mut().logs.push(format!(
                            "wasi output: {}",
                            String::from_utf8_lossy(&text)
                        ));
                    }
                    0
                },
            )
            .map_err(|e| bad(format!("could not provide `wasi.fd_write`: {e}")))?;
        linker
            .func_wrap(
                "wasi_snapshot_preview1",
                "proc_exit",
                |mut caller: Caller<'_, WasmState>, code: i32| {
                    caller
                        .data_mut()
                        .logs
                        .push(format!("wasi proc_exit({code}) requested by the module"));
                },
            )
            .map_err(|e| bad(format!("could not provide `wasi.proc_exit`: {e}")))?;

        let instance: Instance = linker
            .instantiate_and_start(&mut store, &module)
            .map_err(|e| bad(format!("instantiating the module failed: {e}")))?;
        let memory = instance.get_memory(&store, "memory").ok_or_else(|| {
            bad("the module exports no `memory`: the host places arguments in it".to_string())
        })?;
        let invoke = instance
            .get_typed_func::<(i32, i32, i32, i32, i32), i32>(&store, "bb_invoke")
            .map_err(|e| {
                bad(format!(
                    "the module exports no `bb_invoke(cap_ptr, cap_len, args_ptr, args_len, \
                     out_ptr) -> i32`: {e}"
                ))
            })?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&store, "bb_alloc")
            .ok();
        Ok(Self {
            ext_id: manifest.id.clone(),
            store,
            memory,
            alloc,
            invoke,
            fuel_per_call: WASM_FUEL_PER_CALL,
        })
    }

    fn place(&mut self, bytes: &[u8]) -> Result<i32, ExtHostError> {
        let len = bytes.len().max(1) as i32;
        let ptr = match &self.alloc {
            Some(alloc) => alloc
                .call(&mut self.store, len)
                .map_err(|e| ExtHostError::Backend {
                    id: self.ext_id.clone(),
                    backend: "wasm".to_string(),
                    reason: format!("`bb_alloc({len})` trapped: {e}"),
                })?,
            None => {
                return Err(ExtHostError::Backend {
                    id: self.ext_id.clone(),
                    backend: "wasm".to_string(),
                    reason: "the module exports no `bb_alloc(n) -> i32`, so the host cannot \
                             place arguments in its memory: add the allocator (a `Vec<u8>`-like \
                             bump arena is enough)"
                        .to_string(),
                })
            }
        };
        if ptr <= 0 {
            return Err(ExtHostError::Backend {
                id: self.ext_id.clone(),
                backend: "wasm".to_string(),
                reason: format!("`bb_alloc({len})` answered {ptr}: an allocator must return a \
                                 positive offset into `memory`"),
            });
        }
        self.memory
            .write(&mut self.store, ptr as usize, bytes)
            .map_err(|e| ExtHostError::Backend {
                id: self.ext_id.clone(),
                backend: "wasm".to_string(),
                reason: format!("writing {len} bytes at {ptr} failed: {e}"),
            })?;
        Ok(ptr)
    }
}

/// Reads `len` bytes at `ptr` out of the caller's `memory`, or nothing.
fn read_caller(caller: &Caller<'_, WasmState>, ptr: i32, len: i32) -> Vec<u8> {
    if ptr < 0 || len <= 0 {
        return Vec::new();
    }
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Vec::new();
    };
    // `Memory::read` refuses an out-of-bounds range, which is the right
    // answer: a module that names a range outside its own memory has a bug,
    // and an empty log line is better than a panic in the host.
    let mut buffer = vec![0u8; len as usize];
    match memory.read(caller, ptr as usize, &mut buffer) {
        Ok(()) => buffer,
        Err(_) => Vec::new(),
    }
}

/// Views `len` `f64` values at `ptr` in the module's own memory.
///
/// The range is bounds-checked against the module's live memory and then handed
/// to [`BbSliceF64`], which refuses a null-with-length, an overlong length and
/// an unaligned address. Nothing here constructs a reference the ABI would have
/// refused: a module is arbitrary code, and a `&[f64]` at an odd address is
/// undefined behaviour that no check afterwards can undo.
fn f64_view<'a>(
    caller: &'a Caller<'_, WasmState>,
    ptr: i32,
    len: i32,
) -> Result<&'a [f64], String> {
    let (offset, count) = f64_range(caller, ptr, len)?;
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Err("the module exports no `memory`".to_string());
    };
    let data = memory.data(caller);
    let view = BbSliceF64 {
        ptr: data[offset..].as_ptr() as *const f64,
        len: count,
    };
    // SAFETY: `offset + count * 8 <= data.len()` was checked in `f64_range`,
    // and `BbSliceF64::as_slice` checks the alignment before building a slice.
    unsafe { view.as_slice() }.map_err(|e| e.to_string())
}

/// As [`f64_view`], mutably, for an import that writes into the module's field.
fn f64_view_mut<'a>(
    caller: &'a mut Caller<'_, WasmState>,
    ptr: i32,
    len: i32,
) -> Result<&'a mut [f64], String> {
    let (offset, count) = {
        // The bounds check needs a shared borrow; it is released before the
        // mutable one below.
        let shared: &Caller<'_, WasmState> = caller;
        f64_range(shared, ptr, len)?
    };
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Err("the module exports no `memory`".to_string());
    };
    let data = memory.data_mut(caller);
    let view = BbSliceMutF64 {
        ptr: data[offset..].as_mut_ptr() as *mut f64,
        len: count,
    };
    // SAFETY: as `f64_view`; `data_mut` gives exclusive access to the module's
    // memory for this call, and the range was checked against its length.
    unsafe { view.as_mut_slice() }.map_err(|e| e.to_string())
}

/// The bounds half of the view: where the run starts and how many values fit.
fn f64_range(caller: &Caller<'_, WasmState>, ptr: i32, len: i32) -> Result<(usize, usize), String> {
    if ptr < 0 {
        return Err(format!("offset {ptr} is negative"));
    }
    if len < 0 {
        return Err(format!("length {len} is negative"));
    }
    let bytes = (len as usize)
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| format!("length {len} overflows a byte count"))?;
    let end = (ptr as usize)
        .checked_add(bytes)
        .ok_or_else(|| format!("offset {ptr} plus {bytes} bytes overflows"))?;
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Err("the module exports no `memory`".to_string());
    };
    let available = memory.data(caller).len();
    if end > available {
        return Err(format!(
            "{len} f64 at {ptr} needs {end} bytes but the module's memory is {available} bytes"
        ));
    }
    Ok((ptr as usize, len as usize))
}

impl ExtensionBackend for WasmBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Wasm
    }

    fn invoke(
        &mut self,
        capability: &str,
        args_json: &[u8],
        ctx: &mut InvokeContext<'_>,
    ) -> Result<Vec<u8>, ExtHostError> {
        // The id is copied out before anything borrows `self` mutably. A
        // closure that captured `self.ext_id` held a shared borrow of `self`
        // for the whole body, which conflicts with `self.place(&mut self)` —
        // the compiler is right, and one clone per call is the cheapest fix
        // that keeps the refusal messages naming the extension.
        let ext_id = self.ext_id.clone();
        let bad = move |reason: String| ExtHostError::Backend {
            id: ext_id.clone(),
            backend: "wasm".to_string(),
            reason,
        };
        if ctx.cancelled() {
            return Err(ExtHostError::Invoke {
                address: capability.to_string(),
                reason: "cancelled before the module started".to_string(),
            });
        }
        self.store.data_mut().logs.clear();
        self.store.data_mut().cancel = CancelPtr(ctx.cancel as *const _);
        self.store.data_mut().vram_limit_bytes = ctx.vram_limit_bytes;
        // Fresh fuel per call: a spent budget must not leak into the next
        // invocation, or a mod would work once and fail afterwards.
        self.store
            .set_fuel(self.fuel_per_call)
            .map_err(|e| bad(format!("fuel metering is off: {e}")))?;

        let cap_ptr = self.place(capability.as_bytes())?;
        // A null args pointer reads as "no arguments" in the module ABI, so
        // an empty payload allocates one byte and passes length 0.
        let args_ptr = self.place(args_json)?;
        let out_ptr = self.place(&[0u8; 8])?;

        let code = self.invoke.call(
            &mut self.store,
            (
                cap_ptr,
                capability.len() as i32,
                args_ptr,
                args_json.len() as i32,
                out_ptr,
            ),
        );
        let logs: Vec<String> = std::mem::take(&mut self.store.data_mut().logs);
        for line in logs {
            ctx.log(line);
        }
        self.store.data_mut().cancel = CancelPtr(std::ptr::null());
        let code = match code {
            Ok(code) => code,
            Err(e) => {
                // A trap has already been caught by the engine and the store
                // is still usable; report the trap's own words.
                let text = e.to_string();
                return Err(ExtHostError::Invoke {
                    address: capability.to_string(),
                    reason: if text.contains("fuel") {
                        format!(
                            "the module used its whole fuel budget ({}) before answering: \
                             bound the work, or move a long kernel to a `native` capability",
                            self.fuel_per_call
                        )
                    } else {
                        format!("the module trapped: {text}")
                    },
                });
            }
        };

        let mut header = [0u8; 8];
        self.memory
            .read(&self.store, out_ptr as usize, &mut header)
            .map_err(|e| bad(format!("reading the answer header failed: {e}")))?;
        let payload_ptr = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let payload_len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        let payload = if payload_len == 0 {
            Vec::new()
        } else {
            let mut buffer = vec![0u8; payload_len];
            self.memory
                .read(&self.store, payload_ptr, &mut buffer)
                .map_err(|e| bad(format!("reading the answer at {payload_ptr} failed: {e}")))?;
            buffer
        };
        if code != status::OK {
            if payload.is_empty() {
                return Err(ExtHostError::Invoke {
                    address: capability.to_string(),
                    reason: format!("the module answered status {code} with no message"),
                });
            }
            return Err(ExtHostError::Invoke {
                address: capability.to_string(),
                reason: String::from_utf8_lossy(&payload).to_string(),
            });
        }
        Ok(payload)
    }

    fn memory_bytes(&self) -> u64 {
        // `Memory::size` is in WebAssembly pages, and the trait contract (and
        // the manager's RAM column) is bytes. Returning the page count made a
        // 1 MiB module show as `16 B` of resident memory.
        self.memory.size(&self.store) * WASM_PAGE_BYTES
    }
}
