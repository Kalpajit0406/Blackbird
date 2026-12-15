//! The `rune` backend: a sandboxed `blackbird-script` program.
//!
//! A `.rn` extension is the cheapest way to put *logic* in a mod without a
//! Rust toolchain: the file is text, the sandbox already refuses
//! `std::fs`, `std::process`, `std::net`, environment variables and FFI,
//! and the same budgets that guard `blackbird script run` apply here
//! (instructions, memory, wall clock). Reloading is re-reading a text
//! file, which is why it is the one backend that genuinely hot-reloads in
//! milliseconds.
//!
//! # The argument contract
//!
//! A Rune capability is `pub fn main()` in the module file — Rune's entry
//! point, and the only callable `run_script` will accept. The host injects
//! two constants ahead of the module source:
//!
//! ```rune
//! const BB_EXT_CAPABILITY = "user.my_mod.polar";
//! const BB_EXT_ARGS = "{\"alpha_deg\":4.0}";
//! ```
//!
//! so the module reads its own address and its caller's arguments without
//! the host having to rewrite the module's body. `main()`'s return value is
//! the capability's answer. A module that returns a non-finite number is
//! refused by name — `blackbird-script` already intercepts every `f32`/
//! `f64` at any nesting depth, because `serde_json` would otherwise write
//! `null` and a `null` headline reads like a measured zero.
//!
//! # Budgets
//!
//! The defaults are the script sandbox's own: 10M instructions, 16 MiB,
//! 5 s. A Rune extension is not the backend for a long solve — that is what
//! `native` and `wasm` are for — and the timeout is enforced in a worker
//! thread, so a runaway module leaves the host healthy rather than frozen.

use std::path::{Path, PathBuf};

use blackbird_ext_abi::BackendKind;
use blackbird_script::{check_script, run_script, ScriptConfig};

use crate::registry::{ExtensionBackend, InvokeContext};
use crate::{read_text, ExtHostError};

/// Largest `.rn` module this backend admits, matching the script sandbox's
/// own source budget plus room for the injected constants.
pub const MAX_RUNE_EXT_BYTES: usize = 1024 * 1024;

/// A loaded Rune extension.
pub struct RuneBackend {
    ext_id: String,
    /// The module source exactly as read, without the injected prelude.
    source: String,
    source_sha256: String,
    dir: PathBuf,
    default_capability: String,
    /// Every address the manifest declares. `main()` is the only callable
    /// entry point, so the manifest is the whole declaration of what exists;
    /// an address outside it is refused rather than run.
    declared: Vec<String>,
}

impl std::fmt::Debug for RuneBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuneBackend")
            .field("ext_id", &self.ext_id)
            .field("declared", &self.declared)
            .finish_non_exhaustive()
    }
}

impl RuneBackend {
    pub fn load(
        manifest: &blackbird_ext_abi::ExtensionManifest,
        entry: &Path,
    ) -> Result<Self, ExtHostError> {
        let source = read_text(entry)?;
        if source.len() > MAX_RUNE_EXT_BYTES {
            return Err(ExtHostError::Backend {
                id: manifest.id.clone(),
                backend: "rune".to_string(),
                reason: format!(
                    "{}: {} bytes is past the {MAX_RUNE_EXT_BYTES} byte module budget",
                    entry.display(),
                    source.len()
                ),
            });
        }
        // Admission compiles the module *without* running it. Refusing here
        // means `ext load` cannot succeed for a module that could never run,
        // which is the difference between "loaded" and "will fail at call".
        //
        // The unit admitted is the one the host will run: the module with the
        // two injected constants in front of it. Checking the bare module
        // instead rejected every extension that reads `BB_EXT_CAPABILITY` —
        // which is the documented way to write one.
        let default_capability = manifest
            .capabilities
            .first()
            .map(|c| c.id.clone())
            .ok_or_else(|| ExtHostError::Backend {
                id: manifest.id.clone(),
                backend: "rune".to_string(),
                reason: "no capabilities declared: a Rune module answers at least one".to_string(),
            })?;
        let admission_source = composed_source(&default_capability, "{}", &source);
        let report = check_script(&admission_source).map_err(|e| ExtHostError::Backend {
            id: manifest.id.clone(),
            backend: "rune".to_string(),
            reason: format!("{}: {e}", entry.display()),
        })?;
        if !report.valid {
            return Err(ExtHostError::Backend {
                id: manifest.id.clone(),
                backend: "rune".to_string(),
                reason: format!(
                    "{} does not pass admission: {}",
                    entry.display(),
                    report.diagnostics.join("; ")
                ),
            });
        }
        let dir = entry
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        Ok(Self {
            ext_id: manifest.id.clone(),
            source_sha256: crate::sha256_hex(source.as_bytes()),
            source,
            dir,
            declared: manifest
                .capabilities
                .iter()
                .map(|c| c.id.clone())
                .collect::<Vec<_>>(),
            default_capability,
        })
    }

    /// The module's own digest, which is what `ext reload` compares.
    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }
}

impl ExtensionBackend for RuneBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Rune
    }

    fn invoke(
        &mut self,
        capability: &str,
        args_json: &[u8],
        ctx: &mut InvokeContext<'_>,
    ) -> Result<Vec<u8>, ExtHostError> {
        if ctx.cancelled() {
            return Err(ExtHostError::Invoke {
                address: capability.to_string(),
                reason: "cancelled before the module started".to_string(),
            });
        }
        let capability = if capability.is_empty() {
            self.default_capability.clone()
        } else {
            capability.to_string()
        };
        if !self.declared.iter().any(|c| c == &capability) {
            return Err(ExtHostError::Invoke {
                address: capability.clone(),
                reason: format!(
                    "extension `{}` does not declare `{capability}` (declared: {}). Rune's only \
                     callable entry point is `main()`, so the manifest is the complete list of \
                     addresses this module answers: add `{capability}` to `capabilities` in \
                     extension.json, or call one of the declared ones",
                    self.ext_id,
                    self.declared.join(", ")
                ),
            });
        }
        let args = String::from_utf8_lossy(args_json).to_string();
        let source = composed_source(&capability, &args, &self.source);
        if source.len() > MAX_RUNE_EXT_BYTES + 64 * 1024 {
            return Err(ExtHostError::Invoke {
                address: capability,
                reason: format!(
                    "the module plus its injected arguments is {} bytes, past the module \
                     budget: pass less data to the capability, or use a `wasm` capability for \
                     bulk arrays",
                    source.len()
                ),
            });
        }
        let cfg = ScriptConfig {
            project_root: self.dir.clone(),
            ..ScriptConfig::default()
        };
        let outcome = run_script(&source, None, &cfg).map_err(|e| {
            ctx.log(format!("rune: {e}"));
            ExtHostError::Invoke {
                address: capability.clone(),
                reason: format!("the sandbox refused the run: {e}"),
            }
        })?;
        for line in &outcome.logs {
            ctx.log(line.clone());
        }
        let answer = outcome.return_value;
        serde_json::to_vec(&answer).map_err(|e| ExtHostError::Invoke {
            address: capability,
            reason: format!("the module's answer could not be serialized: {e}"),
        })
    }

    fn memory_bytes(&self) -> u64 {
        // What this backend holds between calls: the module source (the
        // sandbox compiles and runs it per call). The 16 MiB `memory_limit_bytes`
        // is a per-call allowance, not resident memory, so it is not added here.
        self.source.len() as u64
    }
}

/// The unit the host compiles: two injected constants, then the module.
///
/// One function for both admission and execution, so `ext load` validates
/// exactly the program `ext call` runs. Checking the bare module instead
/// rejected every extension that reads `BB_EXT_CAPABILITY`.
fn composed_source(capability: &str, args: &str, module: &str) -> String {
    format!(
        "const BB_EXT_CAPABILITY = {};\nconst BB_EXT_ARGS = {};\n\n{}\n",
        rune_string_literal(capability),
        rune_string_literal(args),
        module
    )
}

/// Escapes a string as a Rune string literal.///
/// Backslash first, then the quote, then the control characters a JSON
/// payload can carry. Rune's string escapes match Rust's for these, so a
/// JSON document survives the round trip byte for byte.
pub fn rune_string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_literal_escapes_the_characters_a_json_payload_carries() {
        assert_eq!(rune_string_literal(r#"{"a":1}"#), r#""{\"a\":1}""#);
        assert_eq!(
            rune_string_literal("back\\slash"),
            "\"back\\\\slash\""
        );
        assert_eq!(rune_string_literal("a\nb\tc"), "\"a\\nb\\tc\"");
    }

    fn manifest() -> blackbird_ext_abi::ExtensionManifest {
        blackbird_ext_abi::ExtensionManifest {
            schema_version: blackbird_ext_abi::EXT_SCHEMA_VERSION.to_string(),
            abi_version: blackbird_ext_abi::EXT_ABI_VERSION,
            id: "user.rn".to_string(),
            name: "Rune mod".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Rune,
            entry: Some("mod.rn".to_string()),
            capabilities: vec![blackbird_ext_abi::CapabilityDecl {
                kind: blackbird_ext_abi::CapabilityKind::McpTool,
                id: "user.rn.echo".to_string(),
                mode: blackbird_ext_abi::CapabilityMode::Add,
                target: None,
                priority: 0,
                entry: None,
                description: None,
                params_schema: None,
            }],
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: None,
            authors: Vec::new(),
        }
    }

    /// Gate: a module reads its own address and its arguments through the
    /// injected constants, and its return value is the capability's answer.
    #[test]
    fn a_module_reads_its_capability_and_arguments_and_answers_with_its_return_value() {
        let dir = std::env::temp_dir().join(format!("bb-rune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mod.rn");
        std::fs::write(
            &path,
            "pub fn main() {\n    #{\"capability\": BB_EXT_CAPABILITY, \"args\": BB_EXT_ARGS}\n}\n",
        )
        .unwrap();
        let mut backend = RuneBackend::load(&manifest(), &path).unwrap();
        let mut ctx = InvokeContext {
            extension_id: "user.rn",
            capability: "user.rn.echo",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let out = backend
            .invoke("user.rn.echo", br#"{"alpha_deg":4}"#, &mut ctx)
            .expect("the module runs");
        let value: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(value["capability"], "user.rn.echo");
        assert_eq!(value["args"], r#"{"alpha_deg":4}"#);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Gate: a module that does not compile is refused at load, not at the
    /// first call.
    #[test]
    fn a_module_that_does_not_compile_is_refused_at_load() {
        let dir = std::env::temp_dir().join(format!("bb-rune-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mod.rn");
        std::fs::write(&path, "pub fn main( {\n").unwrap();
        let err = RuneBackend::load(&manifest(), &path).unwrap_err().to_string();
        assert!(err.contains("does not pass admission"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Gate: a Rune module that loops past its wall-clock budget is refused
    /// and the host is still usable afterwards.
    #[test]
    fn a_runaway_module_times_out_and_the_host_stays_healthy() {
        let dir = std::env::temp_dir().join(format!("bb-rune-loop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mod.rn");
        // An infinite loop in Rune: the sandbox's fuel exits it, and if the
        // fuel were disabled the wall clock would.
        std::fs::write(&path, "pub fn main() {\n    loop {\n    }\n}\n").unwrap();
        let mut backend = RuneBackend::load(&manifest(), &path).unwrap();
        let mut ctx = InvokeContext {
            extension_id: "user.rn",
            capability: "user.rn.echo",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let err = backend
            .invoke("user.rn.echo", b"{}", &mut ctx)
            .expect_err("a runaway module must be refused");
        let text = err.to_string();
        let config = ScriptConfig::default();
        // The refusal names the concrete limit it hit: either the instruction
        // budget or the wall clock, with the configured number. A generic
        // "sandbox refused" that hid which limit fired would leave a module
        // author guessing whether to shorten the loop or raise a budget.
        let instruction = format!("instruction_budget: {}", config.instruction_budget);
        let timeout = format!("{} ms", config.wall_clock_timeout_ms);
        assert!(
            (text.contains("script budget exceeded") && text.contains(&instruction))
                || (text.contains("script wall-clock timeout exceeded") && text.contains(&timeout)),
            "expected the budget or timeout with its configured number, got: {text}"
        );
        // The host still answers: the sandbox isolated the runaway rather
        // than taking the process with it.
        let healthy = dir.join("healthy.rn");
        std::fs::write(&healthy, "pub fn main() {\n    #{\"ok\": true}\n}\n").unwrap();
        let mut healthy = RuneBackend::load(&manifest(), &healthy).unwrap();
        let out = healthy
            .invoke("user.rn.echo", b"{}", &mut ctx)
            .expect("the host keeps answering after a runaway");
        let value: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(value["ok"], true);
        // The runaway module is still refused on a second call.
        let err = backend.invoke("user.rn.echo", b"{}", &mut ctx);
        assert!(err.is_err(), "still looping, still refused");
        std::fs::remove_dir_all(&dir).ok();
    }
}
