use super::*;
use crate::registry::{ExtensionBackend, InvokeContext};
use blackbird_ext_abi::{BackendKind, ExtensionManifest};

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

    /// Gate (Mods.md section 2.2 / 3.1, P1-3): `host.invoke` is a refusal by
    /// contract, not an unwired promise. A module that calls it with another
    /// capability's id gets `UNKNOWN_CAPABILITY` (`-2`) back, and the call's
    /// log names the requested id and the `wrap` alternative. Native's
    /// `BbHostVTableV1.invoke_capability` has the matching gate in `native.rs`.
    #[test]
    fn a_reentry_through_host_invoke_is_refused_by_contract() {
        let reentry = r#"
(module
  (import "host" "invoke" (func $invoke (param i32 i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 100) "user.wasm.inner")
  (func (export "bb_alloc") (param $n i32) (result i32) (i32.const 512))
  (func (export "bb_invoke")
    (param i32) (param i32) (param i32) (param i32) (param $out i32) (result i32)
    ;; Ask the host to call another capability; keep the status it answers.
    (i32.store (i32.const 8)
      (call $invoke (i32.const 100) (i32.const 15) (i32.const 0) (i32.const 0) (i32.const 0)))
    ;; answer {"ok":true} at 64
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
        let path = write_module("reentry", reentry);
        let mut backend = WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
            .expect("the re-entry module loads");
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
        assert_eq!(
            backend.read_i32_at(8),
            blackbird_ext_abi::c_abi::status::UNKNOWN_CAPABILITY,
            "host.invoke must answer UNKNOWN_CAPABILITY (-2)"
        );
        let logs = ctx.logs.join("\n");
        assert!(logs.contains("user.wasm.inner"), "{logs}");
        assert!(logs.contains("wrap"), "{logs}");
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

    /// Measurement, not a gate (run with `-- --ignored --nocapture`): the
    /// cost of loading one module once and invoking it 2,000 times on the
    /// engine this build selected. Used to record the `wasmi` vs `wasmtime`
    /// startup/call delta in `Mods.md` section 6.
    ///
    /// `bb_alloc` answers one fixed scratch base on purpose: the bump
    /// allocator in `MINIMAL` would walk into the answer region after a few
    /// dozen calls and make the comparison measure a corrupt answer.
    #[test]
    #[ignore]
    fn the_engine_cost_is_measured_not_gated() {
        const COST: &str = r#"
(module
  (memory (export "memory") 1)
  (func (export "bb_alloc") (param i32) (result i32) (i32.const 512))
  (func (export "bb_invoke")
    (param i32) (param i32) (param i32) (param i32) (param $out i32) (result i32)
    ;; answer {"ok":true} at 64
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
        let path = write_module("cost", COST);
        let start = std::time::Instant::now();
        let mut backend =
            WasmBackend::load(&manifest(), &path, &path.parent().unwrap().join("cache"))
                .expect("the cost module loads");
        let load_ms = start.elapsed().as_secs_f64() * 1e3;
        let mut ctx = InvokeContext {
            extension_id: "user.wasm",
            capability: "user.wasm.thing",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        const N: u32 = 2_000;
        let start = std::time::Instant::now();
        for _ in 0..N {
            let out = backend
                .invoke("user.wasm.thing", b"{\"a\":1}", &mut ctx)
                .expect("the module answers");
            assert_eq!(out, br#"{"ok":true}"#);
        }
        let invoke_ms = start.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "WASM_ENGINE={} load_ms={load_ms:.2} invokes={N} invoke_ms={invoke_ms:.2} per_invoke_us={:.2}",
            crate::WASM_ENGINE,
            invoke_ms * 1000.0 / f64::from(N)
        );
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }