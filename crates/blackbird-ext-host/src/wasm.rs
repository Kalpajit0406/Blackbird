//! The `wasm` backend: a `.wasm` module run by the `wasmi` interpreter.
//!
//! # Why `wasmi` is the default
//!
//! It is pure Rust. There is no C++ toolchain to install, no JIT to ask for
//! executable pages, and the same module gives the same answer on every
//! host — which matters for a simulator whose whole claim is reproducible
//! numbers. The cost is speed: `wasmi` interprets, so a mod that wants to be
//! a hot inner loop is better as `native`. The `wasmtime-jit` Cargo feature
//! reserves the Cranelift path for exactly that case; it is **not wired in
//! this cycle** (the dependency is pinned in the workspace, the feature is
//! declared, and a build that asks for it still gets `wasmi` — the manifest
//! note below says so rather than silently doing something slower than the
//! operator asked for).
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

/// Fuel granted to one capability call.
///
/// `wasmi` meters at roughly one fuel unit per instruction. Two billion is
/// far more than any bounded mod needs and still stops a runaway loop in a
/// few seconds — the point is that it *stops*, with a message, rather than
/// freezing a `blackbird run`.
pub const WASM_FUEL_PER_CALL: u64 = 2_000_000_000;

/// One WebAssembly linear-memory page, in bytes.
///
/// `Memory::size` answers pages; every budget, limit and reported figure in
/// this module and its trait is bytes, so the conversion lives in one named
/// constant instead of a `65536` at each call site.
pub const WASM_PAGE_BYTES: u64 = 65_536;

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
    fn with_fuel_budget(mut self, fuel: u64) -> Self {
        self.fuel_per_call = fuel;
        self
    }

    /// Reads one `f64` out of the module's memory. Test-only: it is how a gate
    /// observes a value the module *stored*, without asking the module to
    /// format a float into JSON (which would test the formatting, not the
    /// transfer).
    #[cfg(test)]
    fn read_f64_at(&self, offset: usize) -> f64 {
        let mut buffer = [0u8; 8];
        self.memory
            .read(&self.store, offset, &mut buffer)
            .expect("the test reads a range the module owns");
        f64::from_le_bytes(buffer)
    }

    /// Reads one `i32` out of the module's memory. Test-only, as `read_f64_at`.
    #[cfg(test)]
    fn read_i32_at(&self, offset: usize) -> i32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> ExtensionManifest {
        ExtensionManifest {
            schema_version: blackbird_ext_abi::EXT_SCHEMA_VERSION.to_string(),
            abi_version: blackbird_ext_abi::EXT_ABI_VERSION,
            id: "user.wasm".to_string(),
            name: "W".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Wasm,
            entry: Some("mod.wasm".to_string()),
            capabilities: Vec::new(),
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: None,
            authors: Vec::new(),
        }
    }

    fn write_module(name: &str, wat: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("bb-wasm-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mod.wasm");
        let bytes = wat::parse_str(wat).expect("the test WAT must compile");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// The smallest module that honours the ABI: a bump allocator, a memory,
    /// and an `bb_invoke` that copies `{"echo":<cap>}` into the out buffer.
    const MINIMAL: &str = r#"
(module
  (memory (export "memory") 1)
  (global $next (mut i32) (i32.const 1024))
  (func (export "bb_alloc") (param $n i32) (result i32)
    (local $ptr i32)
    (local.set $ptr (global.get $next))
    (global.set $next (i32.add (global.get $next) (local.get $n)))
    (local.get $ptr))
  (func (export "bb_invoke")
    (param $cap_ptr i32) (param $cap_len i32)
    (param $args_ptr i32) (param $args_len i32)
    (param $out_ptr i32) (result i32)
    ;; answer at 4096: the literal bytes {"ok":true}
    (i32.store8 (i32.const 4096) (i32.const 123))
    (i32.store8 (i32.const 4097) (i32.const 34))
    (i32.store8 (i32.const 4098) (i32.const 111))
    (i32.store8 (i32.const 4099) (i32.const 107))
    (i32.store8 (i32.const 4100) (i32.const 34))
    (i32.store8 (i32.const 4101) (i32.const 58))
    (i32.store8 (i32.const 4102) (i32.const 116))
    (i32.store8 (i32.const 4103) (i32.const 114))
    (i32.store8 (i32.const 4104) (i32.const 117))
    (i32.store8 (i32.const 4105) (i32.const 101))
    (i32.store8 (i32.const 4106) (i32.const 125))
    (i32.store (local.get $out_ptr) (i32.const 4096))
    (i32.store (i32.add (local.get $out_ptr) (i32.const 4)) (i32.const 11))
    (i32.const 0))
)"#;

    /// Gate (Mods.md §5): a well-formed module answers through the vtable,
    /// and its answer is exactly the bytes it wrote.
    #[test]
    fn a_minimal_module_answers_through_bb_invoke() {
        let path = write_module("minimal", MINIMAL);
        let mut backend = WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
            .expect("the minimal module loads");
        let mut ctx = InvokeContext {
            extension_id: "user.wasm",
            capability: "user.wasm.thing",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let out = backend
            .invoke("user.wasm.thing", b"{\"a\":1}", &mut ctx)
            .expect("the module answers");
        assert_eq!(out, br#"{"ok":true}"#);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Gate (Mods.md §5): a module with no `bb_invoke` is refused at load,
    /// naming the export.
    #[test]
    fn a_module_without_the_entry_export_is_refused_at_load() {
        let path = write_module("bare", "(module (memory (export \"memory\") 1))");
        let err = WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("bb_invoke"), "{err}");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Gate (Mods.md §5): a module that loops forever stops at its fuel
    /// budget, the refusal says so, and the next call still works.
    #[test]
    fn a_runaway_module_exhausts_its_fuel_and_the_host_stays_healthy() {
        let looping = r#"
(module
  (memory (export "memory") 1)
  (global $next (mut i32) (i32.const 1024))
  (func (export "bb_alloc") (param $n i32) (result i32)
    (local $ptr i32)
    (local.set $ptr (global.get $next))
    (global.set $next (i32.add (global.get $next) (local.get $n)))
    (local.get $ptr))
  (func (export "bb_invoke")
    (param i32) (param i32) (param i32) (param i32) (param i32) (result i32)
    (loop $forever (br $forever))
    (i32.const 0))
)"#;
        let path = write_module("loop", looping);
        // A small budget proves the same path the production budget takes.
        // The default is [`WASM_FUEL_PER_CALL`]; asserting on that number
        // would make this test cost a debug-built interpreter's whole budget
        // in wall clock and prove nothing extra.
        let budget = 50_000u64;
        let mut backend = WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
            .unwrap()
            .with_fuel_budget(budget);
        let mut ctx = InvokeContext {
            extension_id: "user.wasm",
            capability: "user.wasm.thing",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let err = backend
            .invoke("user.wasm.thing", b"{}", &mut ctx)
            .expect_err("an infinite loop must stop");
        let text = err.to_string();
        assert!(text.contains("fuel budget"), "{text}");
        // The refusal reports the budget that actually applied, not a
        // constant copied from the source.
        assert!(text.contains(&budget.to_string()), "{text}");
        // Fuel was refreshed for the next call, which therefore traps again
        // rather than reporting a spent budget from the previous call.
        let again = backend.invoke("user.wasm.thing", b"{}", &mut ctx);
        assert!(again.is_err());
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Gate: a module that names an out-of-range buffer is refused, not
    /// allowed to read whatever follows its memory.
    #[test]
    fn an_out_of_range_answer_is_refused() {
        let lying = r#"
(module
  (memory (export "memory") 1)
  (global $next (mut i32) (i32.const 1024))
  (func (export "bb_alloc") (param $n i32) (result i32)
    (local $ptr i32)
    (local.set $ptr (global.get $next))
    (global.set $next (i32.add (global.get $next) (local.get $n)))
    (local.get $ptr))
  (func (export "bb_invoke")
    (param i32) (param i32) (param i32) (param i32) (param $out i32) (result i32)
    (i32.store (local.get $out) (i32.const 60000000))
    (i32.store (i32.add (local.get $out) (i32.const 4)) (i32.const 64))
    (i32.const 0))
)"#;
        let path = write_module("lying", lying);
        let mut backend = WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
            .unwrap();
        let mut ctx = InvokeContext {
            extension_id: "user.wasm",
            capability: "user.wasm.thing",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let err = backend
            .invoke("user.wasm.thing", b"{}", &mut ctx)
            .expect_err("a bad offset must be refused");
        assert!(err.to_string().contains("reading the answer"), "{err}");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Gate (Mods.md §5): a 100,000-element `f64` field crosses the boundary
    /// through the ABI's own slice views, in both directions, and the numbers
    /// arrive exactly.
    ///
    /// The module fills 800 KB of its own memory from the host
    /// (`host.fill_f64`, the mutable [`BbSliceMutF64`] view), hands the same
    /// range back to the host (`host.sum_f64`, the [`BbSliceF64`] view), and
    /// stores what came back. The test reads the module's memory and compares
    /// against the closed-form answer: a byte-copy path that dropped, truncated
    /// or mis-strided the run cannot produce 4,999,950,000.
    #[test]
    fn a_hundred_thousand_f64_cross_the_boundary_through_the_abi_slice_views() {
        let bulk = r#"
(module
  (import "host" "sum_f64" (func $sum (param i32 i32) (result f64)))
  (import "host" "fill_f64" (func $fill (param i32 i32 f64) (result i32)))
  (memory (export "memory") 16)
  (func (export "bb_alloc") (param $n i32) (result i32) (i32.const 512))
  (func (export "bb_invoke")
    (param i32) (param i32) (param i32) (param i32) (param $out i32) (result i32)
    ;; 100_000 f64 at 8192 (8-aligned): 800_000 bytes, ending at 808_192 inside
    ;; the 16-page (1_048_576 byte) memory. Everything the host writes into this
    ;; module lands at 512 (the allocator) or below 64 (scratch), so the field
    ;; is never overwritten by the call's own bookkeeping.
    (local $written i32)
    (local.set $written (call $fill (i32.const 8192) (i32.const 100000) (f64.const 0)))
    ;; What the host wrote: the sum must be 0+1+...+99_999.
    (f64.store (i32.const 8) (call $sum (i32.const 8192) (i32.const 100000)))
    ;; The write's own report, so the test can tell a refusal (-1) from a
    ;; short write.
    (i32.store (i32.const 16) (local.get $written))
    ;; A deliberately misaligned address at the same run: the ABI view must
    ;; refuse it, and a refusal is a NaN plus a log line, never a number.
    (f64.store (i32.const 24) (call $sum (i32.const 8193) (i32.const 100000)))
    ;; A range that runs off the end of memory: refused the same way.
    (f64.store (i32.const 32) (call $sum (i32.const 8192) (i32.const 200000)))
    ;; Answer {"ok":true} at 64.
    (i32.store8 (i32.const 64) (i32.const 123))
    (i32.store8 (i32.const 65) (i32.const 34))
    (i32.store8 (i32.const 66) (i32.const 111))
    (i32.store8 (i32.const 67) (i32.const 107))
    (i32.store8 (i32.const 68) (i32.const 34))
    (i32.store8 (i32.const 69) (i32.const 58))
    (i32.store8 (i32.const 70) (i32.const 116))
    (i32.store8 (i32.const 71) (i32.const 114))
    (i32.store8 (i32.const 72) (i32.const 117))
    (i32.store8 (i32.const 73) (i32.const 101))
    (i32.store8 (i32.const 74) (i32.const 125))
    (i32.store (local.get $out) (i32.const 64))
    (i32.store (i32.add (local.get $out) (i32.const 4)) (i32.const 11))
    (i32.const 0))
)"#;
        let path = write_module("bulk-f64", bulk);
        let mut backend = WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
            .expect("the bulk-transfer module loads");
        let mut ctx = InvokeContext {
            extension_id: "user.wasm",
            capability: "user.wasm.thing",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let out = backend
            .invoke("user.wasm.thing", b"{}", &mut ctx)
            .expect("the module answers");
        assert_eq!(out, br#"{"ok":true}"#);

        // 100,000 values written, so the transfer was not silently short.
        assert_eq!(
            backend.read_i32_at(16),
            100_000,
            "fill_f64 reported a write other than 100,000 elements"
        );
        // sum(0..100_000) exactly, in f64 (every term is an integer below 2^53,
        // so the sum is exact and the comparison is bit-level).
        assert_eq!(
            backend.read_f64_at(8).to_bits(),
            4_999_950_000.0_f64.to_bits(),
            "the 100k f64 round trip did not arrive exactly"
        );
        // The first and last element, read straight out of the module's memory,
        // are the ones the host wrote - the view and the module agree on the
        // stride.
        assert_eq!(backend.read_f64_at(8192), 0.0);
        assert_eq!(backend.read_f64_at(8192 + 99_999 * 8), 99_999.0);

        // Both refusals are visible: NaN at the answer, and a log line naming
        // the reason. A refused range must never read as a zero-length field.
        assert!(
            backend.read_f64_at(24).is_nan(),
            "a misaligned range must be refused, not summed"
        );
        assert!(
            backend.read_f64_at(32).is_nan(),
            "a range past the end of memory must be refused, not summed"
        );
        let logs = ctx.logs.join("\n");
        assert!(logs.contains("not aligned"), "{logs}");
        assert!(logs.contains("but the module's memory is"), "{logs}");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// Gate (Mods.md §5): the memory cap is enforced by the store's limiter, so
    /// a module cannot `memory.grow` past the budget it declared.
    ///
    /// `memory.grow` reports failure as `-1` rather than trapping, which is the
    /// shape a module sees; the test asserts both halves - the module was told
    /// no, and the memory really stayed inside its page budget.
    #[test]
    fn a_module_cannot_grow_past_its_memory_budget() {
        let grower = r#"
(module
  (memory (export "memory") 1)
  (func (export "bb_alloc") (param $n i32) (result i32) (i32.const 512))
  (func (export "bb_invoke")
    (param i32) (param i32) (param i32) (param i32) (param $out i32) (result i32)
    ;; 4096 pages is 256 MiB: far past the 1 MiB budget the manifest states.
    (i32.store (i32.const 8) (memory.grow (i32.const 4096)))
    ;; Growing to exactly the ceiling is allowed: 1 page is committed and 15
    ;; more reach the 16-page (1 MiB) budget, so this answers the old page
    ;; count. The limiter is a total, and a total permits the last page.
    (i32.store (i32.const 12) (memory.grow (i32.const 15)))
    ;; One page past the ceiling is refused, which is the half that matters:
    ;; the module asked for a page it does not have and was told no.
    (i32.store (i32.const 20) (memory.grow (i32.const 1)))
    ;; Answer {"ok":true} at 8192.
    (i32.store8 (i32.const 8192) (i32.const 123))
    (i32.store8 (i32.const 8193) (i32.const 34))
    (i32.store8 (i32.const 8194) (i32.const 111))
    (i32.store8 (i32.const 8195) (i32.const 107))
    (i32.store8 (i32.const 8196) (i32.const 34))
    (i32.store8 (i32.const 8197) (i32.const 58))
    (i32.store8 (i32.const 8198) (i32.const 116))
    (i32.store8 (i32.const 8199) (i32.const 114))
    (i32.store8 (i32.const 8200) (i32.const 117))
    (i32.store8 (i32.const 8201) (i32.const 101))
    (i32.store8 (i32.const 8202) (i32.const 125))
    (i32.store (local.get $out) (i32.const 8192))
    (i32.store (i32.add (local.get $out) (i32.const 4)) (i32.const 11))
    (i32.const 0))
)"#;
        let path = write_module("grower", grower);
        let mut m = manifest();
        m.memory_budget_mb = Some(1);
        let mut backend =
            WasmBackend::load(&m, &path, &path.parent().unwrap().join("cache")).unwrap();
        let mut ctx = InvokeContext {
            extension_id: "user.wasm",
            capability: "user.wasm.thing",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let out = backend
            .invoke("user.wasm.thing", b"{}", &mut ctx)
            .expect("the module answers without being killed");
        assert_eq!(out, br#"{"ok":true}"#);
        assert_eq!(
            backend.read_i32_at(8),
            -1,
            "a 256 MiB grow must be refused under a 1 MiB budget"
        );
        // The module asked for 15 more pages with a 1 MiB (16 page) budget and
        // one page already committed. The limiter is a ceiling on the total, so
        // reaching exactly 16 pages is allowed: `memory.grow` answers the old
        // page count.
        assert_eq!(
            backend.read_i32_at(12),
            1,
            "growing to exactly the budget must be allowed"
        );
        // And one page past the ceiling is refused.
        assert_eq!(
            backend.read_i32_at(20),
            -1,
            "a page past the budget must be refused"
        );
        let pages = backend.memory_bytes() / WASM_PAGE_BYTES;
        assert_eq!(
            pages, 16,
            "memory is {pages} pages, not the 16-page (1 MiB) budget the limiter allows"
        );
        // `memory_bytes` is bytes, not pages: a 16-page module is 1 MiB.
        assert_eq!(backend.memory_bytes(), 16 * WASM_PAGE_BYTES);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
