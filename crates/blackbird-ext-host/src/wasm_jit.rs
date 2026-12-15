//! The `wasm` backend on the `wasmtime` Cranelift JIT (`wasmtime-jit`).
//!
//! Same module ABI, same host imports, same limits and refusals as the
//! `wasmi` backend in `wasm_wasmi.rs`; only the engine changes. The shared
//! gates in `wasm_tests.rs` run against this engine when the feature is on,
//! so an answer under the JIT is checked against the same expectations as an
//! answer under the interpreter.

use std::path::Path;

use blackbird_ext_abi::c_abi::status;
use blackbird_ext_abi::{BbSliceF64, BbSliceMutF64, BackendKind, ExtensionManifest};
use wasmtime::{
    Caller, Config, Engine, Extern, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder,
    TypedFunc,
};

use super::{WASM_FUEL_PER_CALL, WASM_PAGE_BYTES};
use crate::registry::{ExtensionBackend, InvokeContext};
use crate::{ExtHostError, DEFAULT_MEMORY_BUDGET_MB};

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

/// A loaded WASM module running on the Cranelift JIT.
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
            .field("engine", &"wasmtime")
            .field("fuel_per_call", &self.fuel_per_call)
            .finish_non_exhaustive()
    }
}

impl WasmBackend {
    /// Replaces the per-call fuel budget. Test-only, as on the `wasmi`
    /// engine: the production budget is [`WASM_FUEL_PER_CALL`], and a small
    /// budget exercises the same `set_fuel` / trap path.
    #[cfg(test)]
    pub(super) fn with_fuel_budget(mut self, fuel: u64) -> Self {
        self.fuel_per_call = fuel;
        self
    }

    /// Reads one `f64` out of the module's memory. Test-only.
    #[cfg(test)]
    pub(super) fn read_f64_at(&self, offset: usize) -> f64 {
        let mut buffer = [0u8; 8];
        self.memory
            .read(&self.store, offset, &mut buffer)
            .expect("the test reads a range the module owns");
        f64::from_le_bytes(buffer)
    }

    /// Reads one `i32` out of the module's memory. Test-only.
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
        let mut config = Config::new();
        config.consume_fuel(true);
        let engine = Engine::new(&config)
            .map_err(|e| bad(format!("could not create the wasmtime engine: {e}")))?;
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
        // Instantiation runs the module's `start` function and copies its
        // active data segments, and wasmtime meters both. A fresh store has
        // no fuel, so the first data-segment copy trapped with "all fuel
        // consumed by WebAssembly" and a module with a data segment could
        // not even load (found by the P1-3 re-entry gate, whose fixture
        // writes its capability id as a data segment). Give instantiation
        // the same per-call budget a call gets; `invoke` resets it.
        store
            .set_fuel(WASM_FUEL_PER_CALL)
            .map_err(|e| bad(format!("fuel metering is off: {e}")))?;

        let mut linker: Linker<WasmState> = Linker::new(&engine);
        linker
            .func_wrap(
                "host",
                "log",
                |mut caller: Caller<'_, WasmState>, level: i32, ptr: i32, len: i32| {
                    let text = read_caller(&mut caller, ptr, len);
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
                    let phase =
                        String::from_utf8_lossy(&read_caller(&mut caller, ptr, len)).to_string();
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
            .func_wrap(
                "host",
                "cancel_poll",
                |caller: Caller<'_, WasmState>| -> i32 {
                    let ptr = caller.data().cancel.0;
                    if ptr.is_null() {
                        return 0;
                    }
                    // SAFETY: installed for the duration of one call on this
                    // thread; see `CancelPtr`.
                    i32::from(unsafe { (*ptr).is_cancelled() })
                },
            )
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
                    let id =
                        String::from_utf8_lossy(&read_caller(&mut caller, id_ptr, id_len)).to_string();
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
        linker
            .func_wrap(
                "host",
                "sum_f64",
                |mut caller: Caller<'_, WasmState>, ptr: i32, len: i32| -> f64 {
                    match f64_view(&mut caller, ptr, len) {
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

        // Minimal `wasi_snapshot_preview1` shims for Rust `std` crates built
        // for `wasm32-wasip1`: no environment, fd_write routed to the call log,
        // proc_exit recorded. See `wasm_wasmi.rs` for the same list.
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
                    let Ok(memory) = memory_of(&mut caller) else {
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
                    let Ok(memory) = memory_of(&mut caller) else {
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

        let instance = linker
            .instantiate(&mut store, &module)
            .map_err(|e| bad(format!("instantiating the module failed: {e}")))?;
        let memory = instance.get_memory(&mut store, "memory").ok_or_else(|| {
            bad("the module exports no `memory`: the host places arguments in it".to_string())
        })?;
        let invoke = instance
            .get_typed_func::<(i32, i32, i32, i32, i32), i32>(&mut store, "bb_invoke")
            .map_err(|e| {
                bad(format!(
                    "the module exports no `bb_invoke(cap_ptr, cap_len, args_ptr, args_len, \
                     out_ptr) -> i32`: {e}"
                ))
            })?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&mut store, "bb_alloc")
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
                reason: format!(
                    "`bb_alloc({len})` answered {ptr}: an allocator must return a \
                     positive offset into `memory`"
                ),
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

/// The module's exported memory, or the refusal the imports report.
fn memory_of(caller: &mut Caller<'_, WasmState>) -> Result<Memory, String> {
    match caller.get_export("memory") {
        Some(Extern::Memory(memory)) => Ok(memory),
        _ => Err("the module exports no `memory`".to_string()),
    }
}

/// Reads `len` bytes at `ptr` out of the caller's `memory`, or nothing.
fn read_caller(caller: &mut Caller<'_, WasmState>, ptr: i32, len: i32) -> Vec<u8> {
    if ptr < 0 || len <= 0 {
        return Vec::new();
    }
    let Ok(memory) = memory_of(caller) else {
        return Vec::new();
    };
    // `Memory::read` refuses an out-of-range range, which is the right
    // answer: a module that names a range outside its own memory has a bug,
    // and an empty log line is better than a panic in the host.
    let mut buffer = vec![0u8; len as usize];
    match memory.read(&*caller, ptr as usize, &mut buffer) {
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
    caller: &'a mut Caller<'_, WasmState>,
    ptr: i32,
    len: i32,
) -> Result<&'a [f64], String> {
    let memory = memory_of(caller)?;
    let (offset, count) = f64_range(&memory, caller, ptr, len)?;
    let data = memory.data(&*caller);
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
    let memory = memory_of(caller)?;
    let (offset, count) = f64_range(&memory, caller, ptr, len)?;
    let data = memory.data_mut(&mut *caller);
    let view = BbSliceMutF64 {
        ptr: data[offset..].as_mut_ptr() as *mut f64,
        len: count,
    };
    // SAFETY: as `f64_view`; `data_mut` gives exclusive access to the module's
    // memory for this call, and the range was checked against its length.
    unsafe { view.as_mut_slice() }.map_err(|e| e.to_string())
}

/// The bounds half of the view: where the run starts and how many values fit.
fn f64_range(
    memory: &Memory,
    caller: &Caller<'_, WasmState>,
    ptr: i32,
    len: i32,
) -> Result<(usize, usize), String> {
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
        self.store
            .set_fuel(self.fuel_per_call)
            .map_err(|e| bad(format!("fuel metering is off: {e}")))?;

        let cap_ptr = self.place(capability.as_bytes())?;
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
                // `wasmtime::Error`'s `Display` is the top context only; the
                // trap itself ("all fuel consumed by WebAssembly", a bad read,
                // ...) is in the cause chain that `Debug` prints.
                let text = format!("{e:?}");
                return Err(ExtHostError::Invoke {
                    address: capability.to_string(),
                    reason: if text.to_lowercase().contains("fuel") {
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
        // `Memory::size` is in WebAssembly pages; the trait contract (and the
        // manager's RAM column) is bytes.
        self.memory.size(&self.store) * WASM_PAGE_BYTES
    }
}
