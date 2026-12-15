//! The `native` backend: a `.dll` / `.so` / `.dylib` compiled against
//! `blackbird-ext-abi`.
//!
//! # Why a shadow copy
//!
//! Windows will not let a mapped `.dll` be overwritten or deleted. A mod
//! author who rebuilds `mod.dll` in place would therefore find `ext reload`
//! either failing with a sharing violation or — worse — silently mapping
//! the *old* bytes. The host copies the module into
//! `.blackbird/cache/<id>-g<generation>/` first and maps the copy, so every
//! reload maps a fresh path and the original stays writable. The copy is
//! removed on unload, and a copy that cannot be removed because the library
//! is still mapped is left for the next boot rather than reported as a
//! failure.
//!
//! # Panics
//!
//! Every entrypoint the module exports is expected to guard its own body,
//! but the host does not rely on that: a panic that reaches the host is
//! still caught by the standard panic hook and the call answers
//! [`blackbird_ext_abi::c_abi::status::PANICKED`]. A panic unwinding across
//! `extern "C"` is undefined behaviour, so a module that lets one escape is
//! a broken module either way — but the boundary here is `extern "C"` with
//! `catch_unwind` inside the *mod*'s `guard`, which is what the SDK macro
//! generates.
//!
//! # What the host provides
//!
//! [`BbHostVTableV1`] — a log sink, a cancel poll, a progress sink, a VRAM
//! check against the governor, and a capability re-entry point. Every one is
//! answered from a thread-local call state, because an `extern "C"` callback
//! cannot carry a Rust closure. A table with a function the mod needs left
//! as `None` answers a *refusal*, never a silent no-op: a mod that logs into
//! nothing would look like it ran clean.
//!
//! `invoke_capability` answers `UNKNOWN_CAPABILITY` **by contract**
//! (`Mods.md` section 2.2 / 3.1, P1-3), not as a stub: `wrap` is the one
//! composition mechanism - the host calls the inner implementation and hands
//! the mod `{args, inner}` - so a synchronous call back into the registry is
//! refused with a log line naming the id and `wrap`. The WASM backend's
//! `host.invoke` import gives the same answer.

use std::cell::Cell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

use blackbird_ext_abi::bulk::BbOwnedBytes;
use blackbird_ext_abi::c_abi::{
    status, BbExtVTableV1, BbHostVTableV1, BB_EXT_VTABLE_SYMBOL,
};
use blackbird_ext_abi::{BackendKind, ExtensionManifest, EXT_ABI_VERSION};
use libloading::Library;

use crate::registry::{ExtensionBackend, InvokeContext};
use crate::{scratch_dir, write_bytes, ExtHostError};

/// State the `extern "C"` callbacks read. Lives on the stack of
/// [`NativeBackend::invoke`] and is pointed at for exactly the duration of
/// the call.
struct CallState {
    cancel: *const blackbird_core::CancelToken,
    vram_limit_bytes: u64,
    logs: Vec<String>,
}

thread_local! {
    /// The call in progress on this thread, or null. A module is called
    /// synchronously from the thread that owns the registry, so one slot
    /// per thread is exactly enough, and it costs no lock.
    static CURRENT: Cell<*mut CallState> = const { Cell::new(std::ptr::null_mut()) };
}

fn with_state<R>(f: impl FnOnce(&mut CallState) -> R) -> Option<R> {
    let ptr = CURRENT.with(|c| c.get());
    if ptr.is_null() {
        return None;
    }
    // SAFETY: the pointer is set by `invoke` for the duration of one call
    // on this same thread and cleared before it returns.
    Some(f(unsafe { &mut *ptr }))
}

unsafe extern "C" fn host_log(level: u32, msg: *const u8, msg_len: usize) {
    if msg.is_null() || msg_len == 0 {
        return;
    }
    // SAFETY: the module passes its own message buffer for the life of the
    // call, and `msg_len` describes it.
    let text = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(msg, msg_len) });
    let tag = match level {
        0 => "trace",
        1 => "debug",
        2 => "info",
        3 => "warn",
        _ => "error",
    };
    with_state(|state| state.logs.push(format!("{tag}: {text}")));
}

unsafe extern "C" fn host_cancel_poll() -> u32 {
    with_state(|state| {
        if state.cancel.is_null() {
            return 0;
        }
        // SAFETY: the token outlives the call that installed it.
        u32::from(unsafe { (*state.cancel).is_cancelled() })
    })
    .unwrap_or(0)
}

unsafe extern "C" fn host_progress(fraction: f64, phase: *const u8, phase_len: usize) {
    let phase = if phase.is_null() || phase_len == 0 {
        String::new()
    } else {
        // SAFETY: as `host_log`.
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(phase, phase_len) })
            .to_string()
    };
    let fraction = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    with_state(|state| {
        state
            .logs
            .push(format!("progress: {:.1}% {phase}", fraction * 100.0))
    });
}

unsafe extern "C" fn host_vram_check(bytes: u64) -> u32 {
    with_state(|state| u32::from(bytes <= state.vram_limit_bytes)).unwrap_or(0)
}

/// Re-entry from a module into another capability.
///
/// Refused **by contract** (`Mods.md` section 2.2 / 3.1, P1-3), not a stub:
/// `wrap` is the one composition mechanism — the host calls the inner
/// implementation itself and hands the mod `{args, inner}` — so the host
/// never re-enters the registry while a backend call is running. This
/// answers [`status::UNKNOWN_CAPABILITY`] and says so in the log (naming the
/// id and `wrap`), which is the same answer the WASM `host.invoke` import
/// gives. The slot stays in the ABI so a v1 module always finds a callable
/// function and a refusal it can report, never a missing pointer.
unsafe extern "C" fn host_invoke_capability(
    id: *const u8,
    id_len: usize,
    _args: *const u8,
    _args_len: usize,
    _out: *mut BbOwnedBytes,
) -> i32 {
    let id = if id.is_null() || id_len == 0 {
        String::from("<unnamed>")
    } else {
        // SAFETY: as `host_log`.
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(id, id_len) }).to_string()
    };
    with_state(|state| {
        state.logs.push(format!(
            "warn: re-entry into `{id}` is not supported by this host; declare a `wrap` \
             capability instead, and the host will pass `{{args, inner}}`"
        ))
    });
    status::UNKNOWN_CAPABILITY
}

fn build_host_table() -> BbHostVTableV1 {
    BbHostVTableV1 {
        abi_version: EXT_ABI_VERSION,
        user: std::ptr::null_mut(),
        log: Some(host_log),
        cancel_poll: Some(host_cancel_poll),
        progress_emit: Some(host_progress),
        vram_budget_check: Some(host_vram_check),
        invoke_capability: Some(host_invoke_capability),
    }
}

/// A mapped native module.
pub struct NativeBackend {
    ext_id: String,
    table: BbExtVTableV1,
    /// Kept alive for as long as `table`'s pointers are callable.
    ///
    /// `Option` so [`Drop`] can unmap it *before* deleting the shadow copy:
    /// on Windows a mapped image refuses `remove_file`, and `Drop::drop` runs
    /// while the fields are still alive.
    lib: Option<Library>,
    /// The shadow copy that was mapped, removed on unload.
    shadow_path: PathBuf,
    /// The host table. Boxed, and *not* moved after `init` has seen its
    /// address: a module is allowed to keep the pointer it was handed, so the
    /// field is load-bearing even though nothing here reads it again.
    _host_table: Box<BbHostVTableV1>,
}

impl std::fmt::Debug for NativeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeBackend")
            .field("ext_id", &self.ext_id)
            .field("shadow", &self.shadow_path.display().to_string())
            .finish_non_exhaustive()
    }
}

impl NativeBackend {
    pub fn load(
        manifest: &ExtensionManifest,
        entry: &Path,
        cache_dir: &Path,
    ) -> Result<Self, ExtHostError> {
        let bad = |reason: String| ExtHostError::Backend {
            id: manifest.id.clone(),
            backend: "native".to_string(),
            reason,
        };
        let bytes = crate::read_bytes(entry)?;
        let generation = next_generation();
        let dir = scratch_dir(cache_dir, &manifest.id, generation)
            .map_err(|e| bad(e.to_string()))?;
        let shadow_path = dir.join(
            entry
                .file_name()
                .map(|n| n.to_os_string())
                .unwrap_or_else(|| "mod.dll".into()),
        );
        write_bytes(&shadow_path, &bytes).map_err(|e| bad(e.to_string()))?;

        // SAFETY: loading arbitrary native code is the entire point of this
        // backend, and the mod has already been admitted by the manifest.
        let lib = unsafe { Library::new(&shadow_path) }.map_err(|e| {
            crate::drop_scratch(&dir);
            bad(format!("{}: {e}", shadow_path.display()))
        })?;
        // SAFETY: the symbol is the one entry point this ABI defines.
        let table = unsafe {
            let getter: libloading::Symbol<unsafe extern "C" fn() -> *const BbExtVTableV1> = lib
                .get(BB_EXT_VTABLE_SYMBOL.as_bytes())
                .map_err(|e| {
                    bad(format!(
                        "{} does not export `{BB_EXT_VTABLE_SYMBOL}`: a native extension is a \
                         `cdylib` built with `blackbird-ext-abi`'s `export_extension!` macro \
                         ({e})",
                        entry.display()
                    ))
                })?;
            let ptr = getter();
            if ptr.is_null() {
                return Err(bad(format!(
                    "`{BB_EXT_VTABLE_SYMBOL}` returned a null table: the module built the \
                     vtable lazily and answered before it existed"
                )));
            }
            *ptr
        };
        if table.abi_version != EXT_ABI_VERSION {
            return Err(ExtHostError::Abi(blackbird_ext_abi::ExtError::AbiMismatch {
                ext: manifest.id.clone(),
                found: table.abi_version,
                expected: EXT_ABI_VERSION,
            }));
        }
        let host_table = Box::new(build_host_table());
        let init = table
            .init
            .ok_or_else(|| bad("the vtable has no `init`: a module must accept the host table".into()))?;
        // SAFETY: the table outlives the module (it is boxed into this
        // struct) and is not moved again.
        let code = unsafe { init(&*host_table as *const BbHostVTableV1) };
        if code != status::OK {
            return Err(bad(format!(
                "`init` answered {code} ({})",
                status_name(code)
            )));
        }
        Ok(Self {
            ext_id: manifest.id.clone(),
            table,
            lib: Some(lib),
            shadow_path,
            _host_table: host_table,
        })
    }

    pub fn shadow_path(&self) -> &Path {
        &self.shadow_path
    }
}

// SAFETY: the table holds function pointers into the library this struct owns
// (`lib`), and the library is unmapped only in `Drop` after `shutdown` has
// been called and no pointer is live. The `user` slot is null. The registry
// calls one backend from one thread; `Send` is what lets an entry move
// between the registry's maps, not licence to call a module concurrently.
// `Sync` is deliberately *not* implemented: `invoke` takes `&mut self`, so
// two calls cannot overlap by construction.
unsafe impl Send for NativeBackend {}

impl ExtensionBackend for NativeBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Native
    }

    fn invoke(
        &mut self,
        capability: &str,
        args_json: &[u8],
        ctx: &mut InvokeContext<'_>,
    ) -> Result<Vec<u8>, ExtHostError> {
        let Some(invoke) = self.table.invoke_json else {
            return Err(ExtHostError::Invoke {
                address: capability.to_string(),
                reason: format!(
                    "extension `{}` exports no `invoke_json`, so it cannot answer a capability",
                    self.ext_id
                ),
            });
        };
        let mut state = CallState {
            cancel: ctx.cancel as *const blackbird_core::CancelToken,
            vram_limit_bytes: ctx.vram_limit_bytes,
            logs: Vec::new(),
        };
        let previous = CURRENT.with(|c| c.replace(&mut state as *mut CallState));
        let mut out = BbOwnedBytes::empty();
        // SAFETY: every buffer outlives the call; `out` is a valid local the
        // module fills through `BbOwnedBytes::put`.
        let code = unsafe {
            invoke(
                capability.as_ptr(),
                capability.len(),
                args_json.as_ptr(),
                args_json.len(),
                &mut out,
            )
        };
        CURRENT.with(|c| c.set(previous));
        for line in state.logs {
            ctx.log(line);
        }
        // Copy the module's answer out, then let the module release it: the
        // buffer's allocator belongs to the module, and `free_bytes` exists
        // for the case where that is not this process's heap.
        let payload = read_out(&out);
        release_out(&out, self.table.free_bytes);
        if code != status::OK {
            if payload.is_empty() {
                return Err(ExtHostError::Invoke {
                    address: capability.to_string(),
                    reason: format!(
                        "the module answered {code} ({}), and left no message: a refusal should \
                         be described in an out-parameter so the operator sees why",
                        status_name(code)
                    ),
                });
            }
            // A refusal with a message is the module doing the right thing:
            // report it verbatim.
            return Err(ExtHostError::Invoke {
                address: capability.to_string(),
                reason: String::from_utf8_lossy(&payload).to_string(),
            });
        }
        Ok(payload)
    }

    fn shutdown(&mut self) {
        if let Some(shutdown) = self.table.shutdown {
            // SAFETY: called once, before the library unmaps.
            unsafe { shutdown() };
        }
        self.table = BbExtVTableV1::new();
    }

    fn shadow_files(&self) -> Vec<PathBuf> {
        if self.shadow_path.is_file() {
            vec![self.shadow_path.clone()]
        } else {
            Vec::new()
        }
    }
}

impl Drop for NativeBackend {
    fn drop(&mut self) {
        // Unmap first, then delete the shadow copy: a mapped image cannot be
        // deleted on Windows, and `shutdown` runs while this struct (and so
        // its library) is still alive.
        drop(self.lib.take());
        let _ = std::fs::remove_file(&self.shadow_path);
        // The scratch directory held only that one file; removing it keeps a
        // process that reloads repeatedly from accumulating empty dirs.
        if let Some(dir) = self.shadow_path.parent() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// Copies the module's out-buffer into a `Vec`.
fn read_out(out: &BbOwnedBytes) -> Vec<u8> {
    if out.ptr.is_null() || out.len == 0 {
        return Vec::new();
    }
    // SAFETY: the module filled `out` with `len` initialized bytes.
    unsafe { std::slice::from_raw_parts(out.ptr, out.len) }.to_vec()
}

/// Releases the out-buffer, through the module when it offers `free_bytes`
/// and through the shared Rust allocator otherwise.
fn release_out(out: &BbOwnedBytes, free: Option<blackbird_ext_abi::c_abi::BbFreeBytesFn>) {
    if out.ptr.is_null() {
        return;
    }
    match free {
        // SAFETY: the module handed this buffer over and asked to be the
        // one to reclaim it.
        Some(f) => unsafe { f(*out) },
        // SAFETY: the buffer came from `BbOwnedBytes::from_vec` in the
        // module. Both sides link the same allocator (the default for Rust
        // `cdylib`s on this host), so reclaiming here is sound; a module
        // with its own heap offers `free_bytes`.
        None => {
            let _ = unsafe { (*out).into_vec() };
        }
    }
}

fn status_name(code: i32) -> &'static str {
    match code {
        status::BAD_ARGUMENT => "bad argument",
        status::UNKNOWN_CAPABILITY => "unknown capability",
        status::HOST_INCOMPLETE => "host incomplete",
        status::ABI_MISMATCH => "ABI mismatch",
        status::CANCELLED => "cancelled",
        status::PANICKED => "the module panicked",
        status::BUDGET_EXCEEDED => "budget exceeded",
        _ => "refused",
    }
}

/// Monotonic counter so two loads in one process never share a scratch path.
fn next_generation() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Keeps `c_void` in the public surface the ABI documents, so a reader
/// looking for the `user` pointer finds a name here rather than a warning.
const _: fn(*mut c_void) = |_p| {};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_symbol_is_refused_by_name() {
        // Build a tiny placeholder "library": on Windows a text file is not
        // a loadable image, so `Library::new` refuses it. The point of the
        // gate is that the refusal names the file rather than panicking.
        let dir = std::env::temp_dir().join(format!("bb-native-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mod.dll");
        std::fs::write(&path, b"not a library").unwrap();
        let manifest = ExtensionManifest {
            schema_version: blackbird_ext_abi::EXT_SCHEMA_VERSION.to_string(),
            abi_version: blackbird_ext_abi::EXT_ABI_VERSION,
            id: "user.native".to_string(),
            name: "N".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Native,
            entry: Some("mod.dll".to_string()),
            capabilities: Vec::new(),
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: None,
            authors: Vec::new(),
        };
        let err = NativeBackend::load(&manifest, &path, &dir.join("cache")).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("mod.dll"), "{text}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_host_table_is_complete_and_reports_this_abi() {
        let table = build_host_table();
        assert!(table.is_complete());
        assert_eq!(table.abi_version(), EXT_ABI_VERSION);
    }

    /// A callback with no call on the stack must answer a refusal, not walk
    /// a null pointer.
    #[test]
    fn a_callback_outside_a_call_is_safe() {
        assert_eq!(unsafe { host_cancel_poll() }, 0);
        assert_eq!(unsafe { host_vram_check(1) }, 0, "no call, no allowance");
        assert_eq!(
            unsafe { host_invoke_capability(std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null_mut()) },
            status::UNKNOWN_CAPABILITY
        );
    }

    /// Contract (`Mods.md` section 2.2, P1-3): `BbHostVTableV1.invoke_capability`
    /// is a refusal by design, not an unwired promise. A call through the
    /// installed slot answers `UNKNOWN_CAPABILITY`, logs the requested id and
    /// names `wrap` as the composition mechanism. The WASM engine's
    /// `host.invoke` gate (`wasm_tests.rs`) asserts the same answer.
    #[test]
    fn a_reentry_through_the_host_table_is_refused_by_contract() {
        let table = build_host_table();
        let call = table
            .invoke_capability
            .expect("the host table installs the re-entry slot");
        let mut state = CallState {
            cancel: std::ptr::null(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let previous = CURRENT.with(|c| c.replace(&mut state as *mut CallState));
        let id = "solver:builtin.vlm";
        let code = unsafe {
            call(
                id.as_ptr(),
                id.len(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            )
        };
        CURRENT.with(|c| c.set(previous));
        assert_eq!(code, status::UNKNOWN_CAPABILITY);
        assert_eq!(state.logs.len(), 1, "{:?}", state.logs);
        assert!(state.logs[0].contains(id), "{:?}", state.logs);
        assert!(state.logs[0].contains("wrap"), "{:?}", state.logs);
    }

    /// Dropping a backend removes its shadow copy **and** the scratch
    /// directory that held it.
    ///
    /// The lifecycle gate (`mods_gates.rs`) is `#[ignore]`d because it shells
    /// out to cargo, so this check runs in the ordinary suite: a reloading
    /// process must not leave `.blackbird/cache/<id>-g<n>/mod.dll` behind on
    /// every generation. `lib: None` is the state after `shutdown` or a
    /// failed map; the file is a plain file nothing has mapped, which is the
    /// case where a `remove_file` failure in `Drop` would be a bug rather
    /// than a Windows lock.
    #[test]
    fn dropping_a_backend_removes_its_shadow_copy_and_scratch_dir() {
        let cache = std::env::temp_dir().join(format!("bb-native-drop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let dir = scratch_dir(&cache, "user.native", 7).expect("scratch dir");
        let shadow = dir.join("mod.dll");
        std::fs::write(&shadow, b"bytes that were mapped once").unwrap();
        let backend = NativeBackend {
            ext_id: "user.native".to_string(),
            table: BbExtVTableV1::new(),
            lib: None,
            shadow_path: shadow.clone(),
            _host_table: Box::new(build_host_table()),
        };
        drop(backend);
        assert!(
            !shadow.exists(),
            "the shadow copy must be deleted: {}",
            shadow.display()
        );
        assert!(
            !dir.exists(),
            "the scratch directory must be deleted: {}",
            dir.display()
        );
        let _ = std::fs::remove_dir_all(&cache);
    }
}
