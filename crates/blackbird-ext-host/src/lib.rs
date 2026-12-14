//! The extension host: discovery, capability resolution, and the five
//! backends a mod can run on.
//!
//! # The shape of the system
//!
//! `blackbird-ext-abi` owns the *contract* (manifest schema, vtable, bulk
//! arrays, UI description). This crate owns the *running*: it finds
//! extensions, resolves which implementation answers a capability, loads
//! code, and hands a call to the right backend.
//!
//! ```text
//!                    ┌─────────────────────────────┐
//!   scene JSON  ───▶ │  blackbird-ext-host         │
//!   CLI flags   ───▶ │  registry:  slots + layers  │
//!                    │  backends:  declarative     │
//!                    │             rune            │
//!                    │             wasm (wasmi)    │
//!                    │             native (.dll)   │
//!                    │             process         │
//!                    └──────────────┬──────────────┘
//!                                   │ invoke(address, args)
//!                    ┌──────────────▼──────────────┐
//!                    │  first-party implementation │  ← the domain crates
//!                    └─────────────────────────────┘
//! ```
//!
//! # The zero-overhead promise
//!
//! A host with no extension editing a capability never enters this crate on
//! a hot path. `ExtensionRegistry::has_edits()` is one `BTreeMap` walk over
//! the *slots* (not the entries), and it is false for a standard boot with
//! nothing installed — so `run_scene` takes the same branch it took before
//! extensions existed, computes the same numbers, and writes the same
//! receipt bytes. That is the byte-identical-baseline gate.
//!
//! # What a backend may not do
//!
//! None of the five can remove a capability: [`registry::ExtensionRegistry`]
//! has no unregister method, and [`CapabilityMode`] has no `delete`
//! variant. `unload` pops *layers*, which is exactly what makes an override
//! reversible: the implementation underneath was never touched.

pub mod builder;
pub mod declarative;
pub mod native;
pub mod process;
pub mod registry;
pub mod rune;
pub mod scaffold;
pub mod scene_host;
pub mod wasm;

use std::path::{Path, PathBuf};

use blackbird_ext_abi::ExtensionManifest;

// Adapters (CLI, daemon, MCP, UI) describe extensions — a scaffold request
// names a `BackendKind`, a `CapabilityKind` and a `CapabilityMode` — so the
// vocabulary is re-exported here. An adapter that had to depend on
// `blackbird-ext-abi` directly would be a second place that knows the ABI
// version.
pub use blackbird_ext_abi::{
    capability_address, parse_capability_address, AppliedCapability, AppliedExtension, BackendKind,
    CapabilityDecl, CapabilityKind, CapabilityMode, ExtError, ExtFilePin, ALL_CAPABILITY_KINDS,
    EXT_ABI_VERSION, EXT_SCHEMA_VERSION, SEALED_TARGETS,
};

pub use builder::{build_extension, BuildOptions, BuildReport};
pub use declarative::{DeclarativePack, KernelRecord};
pub use registry::{
    BootProfile, BootReport, DiscoveryRoot, ExtensionBackend, ExtensionDetail, ExtensionEntry,
    ExtensionRegistry, ExtensionState, ExtensionSummary, FailureRecord, InvokeContext, LayerEntry,
    McpToolBinding, DISABLED_MARKER, MAX_WRAP_DEPTH,
};
pub use scaffold::{scaffold_extension, ScaffoldReport, ScaffoldRequest};
pub use scene_host::{
    run_scene_with_extensions, run_scene_with_extensions_events, ExtRunError,
};

/// Reads and fully validates an extension directory **without loading it**.
///
/// `ext validate`, the MCP `ext.validate` tool and the UI's manager all need
/// the same answer to "is this directory loadable?", and the answer is three
/// checks — the manifest parses, it validates against the ABI, and every
/// `files[]` pin matches the bytes on disk. Keeping them in one function is
/// what stops `validate` from passing a directory `load` then refuses.
pub fn validate_extension_dir(dir: &Path) -> Result<ExtensionManifest, ExtHostError> {
    let manifest_path = dir.join(builder::MANIFEST_NAME);
    let raw = std::fs::read(&manifest_path).map_err(|e| ExtHostError::io(&manifest_path, e))?;
    let text = String::from_utf8(raw).map_err(|_| ExtHostError::Backend {
        id: dir.display().to_string(),
        backend: "manifest".to_string(),
        reason: format!(
            "{} is not valid UTF-8; an extension manifest is a JSON text file",
            manifest_path.display()
        ),
    })?;
    let manifest =
        ExtensionManifest::from_json_str(&text, &manifest_path.display().to_string())?;
    manifest.validate()?;
    registry::verify_file_pins(&manifest, dir)?;
    Ok(manifest)
}

/// GPU bytes an extension may ask the governor for when its manifest does
/// not state `vram_budget_mb`.
///
/// This is a *per-extension* allowance, not a change to the core ceiling:
/// the governor's 5,000 MB hard limit is sealed and applies to the whole
/// process. 256 MiB is enough for a lattice chunk or a field array and
/// small enough that several mods cannot starve the solver. A mod that
/// needs more says so in its manifest, and the governor still checks the
/// total.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

/// WASM linear-memory ceiling when a manifest states none.
pub const DEFAULT_MEMORY_BUDGET_MB: u64 = 256;

/// Everything the host can refuse, each variant naming the thing and the
/// fix.
#[derive(Debug, thiserror::Error)]
pub enum ExtHostError {
    /// The ABI contract refused something (`delete`, a sealed target, an
    /// ambiguous override, a malformed manifest).
    #[error("{0}")]
    Abi(#[from] blackbird_ext_abi::ExtError),

    #[error(
        "`--profile {given}` is not a boot profile: {remedy}"
    )]
    BadProfile { given: String, remedy: String },

    #[error("extension `{id}` is not known to this host: {remedy}")]
    UnknownExtension { id: String, remedy: String },

    #[error("extension `{id}` is `{state}`: {remedy}")]
    BadState {
        id: String,
        state: String,
        remedy: String,
    },

    #[error(
        "this scene pins extension `{id}`, which cannot be satisfied: {reason}"
    )]
    Pin { id: String, reason: String },

    #[error("could not call `{address}`: {reason}")]
    Invoke { address: String, reason: String },

    /// A backend refused to load, or could not answer, for a reason of its
    /// own (bad pack JSON, a WASM trap, a dead child process).
    #[error("extension backend `{backend}` for `{id}`: {reason}")]
    Backend {
        id: String,
        backend: String,
        reason: String,
    },

    /// The backend this manifest asks for is not compiled into this build.
    #[error(
        "extension `{id}` uses the `{backend}` backend, which this build does not include: \
         {remedy}"
    )]
    FeatureOff {
        id: String,
        backend: String,
        remedy: String,
    },

    #[error("`{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

impl ExtHostError {
    pub fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
        ExtHostError::Io {
            path: path.as_ref().display().to_string(),
            source,
        }
    }
}

/// Builds the runtime for one extension.
///
/// The manifest has already validated and the install plan has already been
/// checked against the live slots, so a failure here is the *module's*
/// problem, not the manifest's — and it leaves the registry untouched,
/// because the caller has not applied the plan yet.
pub fn create_backend(
    manifest: &ExtensionManifest,
    dir: &Path,
    cache_dir: &Path,
) -> Result<Box<dyn ExtensionBackend>, ExtHostError> {
    let entry = manifest
        .entry
        .as_deref()
        .map(|e| dir.join(e))
        .unwrap_or_else(|| dir.to_path_buf());
    match manifest.backend {
        BackendKind::Declarative => Ok(Box::new(declarative::DeclarativePack::load(
            manifest, &entry,
        )?)),
        BackendKind::Rune => Ok(Box::new(rune::RuneBackend::load(manifest, &entry)?)),
        BackendKind::Wasm => {
            #[cfg(feature = "wasm-wasmi")]
            {
                Ok(Box::new(wasm::WasmBackend::load(
                    manifest, &entry, cache_dir,
                )?))
            }
            #[cfg(not(feature = "wasm-wasmi"))]
            {
                let _ = cache_dir;
                Err(ExtHostError::FeatureOff {
                    id: manifest.id.clone(),
                    backend: "wasm".to_string(),
                    remedy: "rebuild with `blackbird-ext-host/wasm-wasmi` (on by default) or \
                             `wasmtime-jit`"
                        .to_string(),
                })
            }
        }
        BackendKind::Native => {
            #[cfg(feature = "native-dll")]
            {
                Ok(Box::new(native::NativeBackend::load(
                    manifest, &entry, cache_dir,
                )?))
            }
            #[cfg(not(feature = "native-dll"))]
            {
                let _ = cache_dir;
                Err(ExtHostError::FeatureOff {
                    id: manifest.id.clone(),
                    backend: "native".to_string(),
                    remedy: "rebuild with `blackbird-ext-host/native-dll` (on by default); \
                             `.wasm` and `.rn` extensions need no native toolchain"
                        .to_string(),
                })
            }
        }
        BackendKind::Process => Ok(Box::new(process::ProcessBackend::start(
            manifest, &entry, dir,
        )?)),
        BackendKind::Builtin => Err(ExtHostError::Backend {
            id: manifest.id.clone(),
            backend: "builtin".to_string(),
            reason: "a `builtin` extension is compiled into the host and registered at boot, so \
                     it cannot be loaded from an extensions directory: remove this manifest, or \
                     change its backend to `declarative`, `rune`, `wasm`, `native` or `process`"
                .to_string(),
        }),
    }
}

/// Lower-case hex SHA-256 of `bytes`, the same digest the pin fields use.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    let mut s = String::with_capacity(64);
    for b in out {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Reads a file, naming it in the error.
pub(crate) fn read_bytes(path: &Path) -> Result<Vec<u8>, ExtHostError> {
    std::fs::read(path).map_err(|e| ExtHostError::io(path, e))
}

/// Reads a UTF-8 text file, naming it in the error.
pub(crate) fn read_text(path: &Path) -> Result<String, ExtHostError> {
    let bytes = read_bytes(path)?;
    String::from_utf8(bytes).map_err(|e| ExtHostError::Backend {
        id: String::new(),
        backend: "file".to_string(),
        reason: format!("{}: {e}", path.display()),
    })
}

/// Writes a file, creating parent directories, naming it in the error.
pub(crate) fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), ExtHostError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| ExtHostError::io(parent, e))?;
    }
    std::fs::write(path, bytes).map_err(|e| ExtHostError::io(path, e))
}

/// A fresh, empty scratch directory under the host cache, named after
/// `ext_id` and `generation` so a hot reload never collides with the copy
/// still mapped by the previous load.
///
/// Windows will not let a `.dll` be overwritten or deleted while it is
/// mapped into a process, which is why a native extension is copied here
/// before `libloading` opens it: the author can rebuild `mod.dll` in place
/// and `ext reload` maps the new bytes from a new scratch copy.
pub(crate) fn scratch_dir(
    cache_dir: &Path,
    ext_id: &str,
    generation: u64,
) -> Result<PathBuf, ExtHostError> {
    let safe: String = ext_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let dir = cache_dir.join(format!("{safe}-g{generation}"));
    std::fs::create_dir_all(&dir).map_err(|e| ExtHostError::io(&dir, e))?;
    Ok(dir)
}

/// Removes a scratch directory, ignoring a failure.
///
/// A file still mapped by a running process cannot be deleted on Windows;
/// that is not an error worth stopping an unload for, and the next boot
/// clears it.
pub(crate) fn drop_scratch(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_digest_matches_a_known_value() {
        // The SHA-256 of the empty string, and of "abc".
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn a_builtin_manifest_is_refused_with_the_reason_that_it_is_compiled_in() {
        let manifest = ExtensionManifest {
            schema_version: blackbird_ext_abi::EXT_SCHEMA_VERSION.to_string(),
            abi_version: blackbird_ext_abi::EXT_ABI_VERSION,
            id: "builtin.test".to_string(),
            name: "T".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Builtin,
            entry: None,
            capabilities: Vec::new(),
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: None,
            authors: Vec::new(),
        };
        let err = create_backend(&manifest, Path::new("."), Path::new(".")).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("compiled into the host"), "{text}");
    }

    #[test]
    fn a_scratch_dir_is_named_by_extension_and_generation() {
        let base = std::env::temp_dir().join(format!("bb-ext-scratch-{}", std::process::id()));
        let one = scratch_dir(&base, "user.plasma/vlm", 3).unwrap();
        assert!(one.ends_with("user.plasma_vlm-g3"), "{}", one.display());
        let two = scratch_dir(&base, "user.plasma/vlm", 4).unwrap();
        assert_ne!(one, two, "a reload must not reuse a mapped path");
        drop_scratch(&base);
    }
}
