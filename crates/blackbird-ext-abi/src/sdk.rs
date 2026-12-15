//! The author-facing side of the ABI: [`export_extension!`].
//!
//! A native extension is a `cdylib` whose entire exported surface is one
//! symbol, `bb_ext_vtable_v1`, returning a pointer to a static
//! [`crate::c_abi::BbExtVTableV1`]. Writing that table by hand is four
//! `unsafe extern "C"` functions and a panic guard, per module, forever —
//! and a mistake in it is undefined behaviour rather than a bad value.
//!
//! The macro writes it once:
//!
//! ```ignore
//! use blackbird_ext_abi::export_extension;
//!
//! fn handle(capability: &str, args: &[u8]) -> Result<Vec<u8>, String> {
//!     match capability {
//!         "user.hello.echo" => Ok(args.to_vec()),
//!         other => Err(format!("`{other}` is not one of my capabilities")),
//!     }
//! }
//!
//! export_extension!(handle);
//! ```
//!
//! What the macro guarantees, so the mod author does not have to:
//!
//! - a panic in `handle` becomes [`crate::c_abi::status::PANICKED`] instead
//!   of unwinding into the host;
//! - an `Err` becomes [`crate::c_abi::status::FAILED`] *and* its message, so
//!   the operator sees why the call was refused;
//! - the ABI version in the table is this crate's, so a host built against a
//!   different `blackbird-ext-abi` refuses the module by number instead of
//!   calling through a layout it does not understand;
//! - the module's `handle` is called with borrowed bytes and returns an
//!   owned `Vec<u8>`, so nothing about the host's allocator leaks into the
//!   mod's code.
//!
//! A WASM extension does **not** use this macro: it exports `memory`,
//! `bb_alloc` and `bb_invoke`, which the interpreter calls directly, and
//! [`export_wasm_extension!`] writes that shape around the same `handle`. The
//! two shapes exist because a dynamic library hands out function pointers and
//! a WASM module does not.

/// Exports `handle` as this ABI's vtable.
///
/// `handle` has the signature
/// `fn(&str, &[u8]) -> Result<Vec<u8>, String>`: the capability's id (its
/// `extension.json` `id`, for example `user.hello.echo`), the JSON
/// arguments, and either the answer bytes or a refusal reason.
#[macro_export]
macro_rules! export_extension {
    ($handle:path) => {
        #[no_mangle]
        pub extern "C" fn bb_ext_vtable_v1() -> *const $crate::c_abi::BbExtVTableV1 {
            unsafe extern "C" fn bb_init(
                host: *const $crate::c_abi::BbHostVTableV1,
            ) -> i32 {
                if host.is_null() {
                    return $crate::c_abi::status::BAD_ARGUMENT;
                }
                // SAFETY: the host hands us a table it owns for the life of
                // the load, and we only read it.
                let host = unsafe { &*host };
                if host.abi_version() != $crate::manifest::EXT_ABI_VERSION {
                    return $crate::c_abi::status::ABI_MISMATCH;
                }
                $crate::c_abi::status::OK
            }

            unsafe extern "C" fn bb_invoke_json(
                capability: *const u8,
                capability_len: usize,
                args: *const u8,
                args_len: usize,
                out: *mut $crate::c_abi::BbOwnedBytes,
            ) -> i32 {
                $crate::c_abi::guard(|| {
                    let name = if capability.is_null() || capability_len == 0 {
                        String::new()
                    } else {
                        // SAFETY: the host passes a buffer of exactly
                        // `capability_len` bytes that outlives this call.
                        String::from_utf8_lossy(unsafe {
                            ::core::slice::from_raw_parts(capability, capability_len)
                        })
                        .into_owned()
                    };
                    let payload: &[u8] = if args.is_null() || args_len == 0 {
                        &[]
                    } else {
                        // SAFETY: as above for `args`.
                        unsafe { ::core::slice::from_raw_parts(args, args_len) }
                    };
                    match $handle(&name, payload) {
                        Ok(bytes) => {
                            // SAFETY: `out` is the host's out-parameter; it
                            // may be null, which `put_out` refuses.
                            unsafe { $crate::c_abi::put_out(out, bytes) };
                            $crate::c_abi::status::OK
                        }
                        Err(reason) => {
                            // SAFETY: as above. The message travels to the
                            // operator, which is the whole point of a
                            // refusal carrying text.
                            unsafe { $crate::c_abi::put_out(out, reason.into_bytes()) };
                            $crate::c_abi::status::FAILED
                        }
                    }
                })
            }

            unsafe extern "C" fn bb_free_bytes(buffer: $crate::c_abi::BbOwnedBytes) {
                // SAFETY: every buffer this module hands out came from
                // `BbOwnedBytes::from_vec` in this same allocator.
                let _ = unsafe { buffer.into_vec() };
            }

            unsafe extern "C" fn bb_shutdown() {}

            static VTABLE: $crate::c_abi::BbExtVTableV1 = $crate::c_abi::BbExtVTableV1 {
                abi_version: $crate::manifest::EXT_ABI_VERSION,
                init: Some(bb_init),
                invoke_json: Some(bb_invoke_json),
                invoke_bulk_f64: None,
                free_bytes: Some(bb_free_bytes),
                shutdown: Some(bb_shutdown),
            };
            &VTABLE
        }
    };
}

/// Exports `handle` as a WASM module (built for `wasm32-wasip1`).
///
/// The host calls `bb_alloc` to place the capability id, the JSON arguments
/// and an eight-byte answer header in the module's linear memory, then calls
/// `bb_invoke(cap_ptr, cap_len, args_ptr, args_len, out_ptr)`. The module
/// writes a little-endian `(u32 offset, u32 length)` header and returns
/// [`crate::c_abi::status::OK`] or [`crate::c_abi::status::FAILED`] (the
/// failure bytes are the refusal text).
///
/// The allocator lives in a thread-local arena that is cleared on the first
/// `bb_alloc` after an answer, so repeated calls do not grow memory without
/// bound while the host's three allocations of one call stay disjoint.
///
/// ```ignore
/// use blackbird_ext_abi::export_wasm_extension;
///
/// fn handle(capability: &str, args: &[u8]) -> Result<Vec<u8>, String> {
///     match capability {
///         "user.hello.echo" => Ok(args.to_vec()),
///         other => Err(format!("`{other}` is not one of my capabilities")),
///     }
/// }
///
/// export_wasm_extension!(handle);
/// ```
#[macro_export]
macro_rules! export_wasm_extension {
    ($handle:path) => {
        ::std::thread_local! {
            static __BB_ALLOCS: ::core::cell::RefCell<
                ::std::vec::Vec<::std::boxed::Box<[u8]>>,
            > = ::core::cell::RefCell::new(::std::vec::Vec::new());
            static __BB_CLEAR_NEXT: ::core::cell::Cell<bool> =
                ::core::cell::Cell::new(false);
            static __BB_ANSWER: ::core::cell::RefCell<::std::vec::Vec<u8>> =
                ::core::cell::RefCell::new(::std::vec::Vec::new());
        }

        #[no_mangle]
        pub extern "C" fn bb_alloc(n: i32) -> i32 {
            if n <= 0 {
                return 0;
            }
            __BB_ALLOCS.with(|allocs| {
                let mut allocs = allocs.borrow_mut();
                if __BB_CLEAR_NEXT.with(|clear| clear.replace(false)) {
                    allocs.clear();
                }
                let mut buffer = ::std::vec![0u8; n as usize].into_boxed_slice();
                let ptr = buffer.as_mut_ptr() as i32;
                allocs.push(buffer);
                ptr
            })
        }

        #[no_mangle]
        pub extern "C" fn bb_invoke(
            cap_ptr: i32,
            cap_len: i32,
            args_ptr: i32,
            args_len: i32,
            out_ptr: i32,
        ) -> i32 {
            fn run(
                cap_ptr: i32,
                cap_len: i32,
                args_ptr: i32,
                args_len: i32,
                out_ptr: i32,
            ) -> i32 {
                // SAFETY: the host allocated every range with `bb_alloc`
                // inside this module's memory and passes an 8-byte header.
                unsafe {
                    let capability: &[u8] = if cap_ptr == 0 || cap_len <= 0 {
                        &[]
                    } else {
                        ::core::slice::from_raw_parts(
                            cap_ptr as usize as *const u8,
                            cap_len as usize,
                        )
                    };
                    let args: &[u8] = if args_ptr == 0 || args_len <= 0 {
                        &[]
                    } else {
                        ::core::slice::from_raw_parts(
                            args_ptr as usize as *const u8,
                            args_len as usize,
                        )
                    };
                    let name = ::std::string::String::from_utf8_lossy(capability).into_owned();
                    let (code, payload) = match $handle(&name, args) {
                        Ok(bytes) => ($crate::c_abi::status::OK, bytes),
                        Err(reason) => (
                            $crate::c_abi::status::FAILED,
                            reason.into_bytes(),
                        ),
                    };
                    __BB_ANSWER.with(|answer| {
                        *answer.borrow_mut() = payload;
                        let answer = answer.borrow();
                        let ptr = answer.as_ptr() as usize as u32;
                        let len = answer.len() as u32;
                        let header =
                            ::core::slice::from_raw_parts_mut(out_ptr as usize as *mut u8, 8);
                        header[0..4].copy_from_slice(&ptr.to_le_bytes());
                        header[4..8].copy_from_slice(&len.to_le_bytes());
                    });
                    __BB_CLEAR_NEXT.with(|clear| clear.set(true));
                    code
                }
            }
            $crate::c_abi::guard(|| run(cap_ptr, cap_len, args_ptr, args_len, out_ptr))
        }
    };
}

#[cfg(test)]
mod tests {
    /// A module body compiled into this crate's tests: the macro has to
    /// produce a table the host can actually call, so the test calls it the
    /// way `native.rs` does.
    fn test_handle(capability: &str, args: &[u8]) -> Result<Vec<u8>, String> {
        match capability {
            "user.test.echo" => Ok(args.to_vec()),
            "user.test.panic" => panic!("a mod that panics"),
            other => Err(format!("`{other}` is not one of my capabilities")),
        }
    }

    crate::export_extension!(test_handle);

    fn invoke(cap: &str, args: &[u8]) -> (i32, Vec<u8>) {
        let table = bb_ext_vtable_v1();
        // SAFETY: the table is a static this test owns.
        let table = unsafe { &*table };
        let mut host = crate::c_abi::BbHostVTableV1::empty();
        host.abi_version = crate::manifest::EXT_ABI_VERSION;
        // SAFETY: the host table outlives the call.
        assert_eq!(unsafe { (table.init.unwrap())(&host) }, 0);
        let mut out = crate::c_abi::BbOwnedBytes::empty();
        // SAFETY: all buffers outlive the call.
        let code = unsafe {
            (table.invoke_json.unwrap())(
                cap.as_ptr(),
                cap.len(),
                args.as_ptr(),
                args.len(),
                &mut out,
            )
        };
        let bytes = if out.ptr.is_null() {
            Vec::new()
        } else {
            // SAFETY: the module filled `out` with `len` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(out.ptr, out.len) }.to_vec();
            // SAFETY: released through the module's own `free_bytes`.
            unsafe { (table.free_bytes.unwrap())(out) };
            bytes
        };
        (code, bytes)
    }

    #[test]
    fn the_macro_exports_a_table_the_host_can_call() {
        let (code, bytes) = invoke("user.test.echo", br#"{"a":1}"#);
        assert_eq!(code, crate::c_abi::status::OK);
        assert_eq!(bytes, br#"{"a":1}"#);
    }

    #[test]
    fn a_refusal_carries_its_message_and_a_panic_is_caught() {
        let (code, bytes) = invoke("user.test.other", b"{}");
        assert_eq!(code, crate::c_abi::status::FAILED);
        assert!(String::from_utf8_lossy(&bytes).contains("not one of my capabilities"));

        let (code, _) = invoke("user.test.panic", b"{}");
        assert_eq!(code, crate::c_abi::status::PANICKED);
    }

    #[test]
    fn a_host_at_another_abi_is_refused() {
        let table = bb_ext_vtable_v1();
        // SAFETY: static table.
        let table = unsafe { &*table };
        let mut host = crate::c_abi::BbHostVTableV1::empty();
        host.abi_version = crate::manifest::EXT_ABI_VERSION + 1;
        // SAFETY: the table outlives the call.
        assert_eq!(
            unsafe { (table.init.unwrap())(&host) },
            crate::c_abi::status::ABI_MISMATCH
        );
        assert_eq!(
            unsafe { (table.init.unwrap())(std::ptr::null()) },
            crate::c_abi::status::BAD_ARGUMENT
        );
    }

}
