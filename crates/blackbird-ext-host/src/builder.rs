//! `blackbird ext build`: turn an extension's source tree into the bytes the
//! host loads, and record them in `extension.json`.
//!
//! # What "build" means per backend
//!
//! | backend | what happens |
//! |---|---|
//! | `declarative` | the pack is parsed and fully validated (`pack.json`), then hashed |
//! | `rune` | the module passes admission (`mod.rn`), then is hashed |
//! | `process` | the entry file must exist; nothing is compiled |
//! | `native` | `cargo build --release`, the `cdylib` is copied beside `extension.json` |
//! | `wasm` | the same, for `--target wasm32-wasip1` |
//!
//! A `builtin` has no source to build: it is compiled into the host.
//!
//! # Why a build rewrites `extension.json`
//!
//! A capability may pin the SHA-256 of the module that answers it
//! ([`blackbird_ext_abi::ExtFilePin`]). The pin is only worth something if it
//! is the hash of the bytes that were just built, so `build` recomputes it
//! rather than leaving the author to run a second command and forget. The
//! rewrite is *additive*: existing pins are refreshed in place, the entry's
//! pin is added when it is missing, and pins for files that are gone are kept
//! and named in the report. The report says whether the manifest changed, so
//! a caller can tell a pin update from a no-op.
//!
//! # Finding the artefact
//!
//! `cargo` is asked for machine-readable output
//! (`--message-format json-render-diagnostics`), which keeps its human
//! diagnostics on stderr *and* reports the exact absolute path of every file
//! the crate produced. That is why this module does not guess between
//! `target/<triple>/release` and `target/release`: a host with
//! `CARGO_TARGET_DIR` set, a target-dir override, or a wrapper script that
//! relocates the tree all produce the same answer. When no artefact is
//! reported the build is refused, naming both the paths it looked in and the
//! tail of cargo's own output.
//!
//! # The wrapper
//!
//! This repository's Windows host needs `scripts\cargo-msvc.ps1` (or
//! `bb-tools\ct.cmd`) rather than plain `cargo`, because a global MinGW
//! `CC`/`CXX` otherwise fails the link with `LNK1143`. [`BuildOptions::cargo`]
//! — or the `BLACKBIRD_CARGO_WRAPPER` environment variable — names one, and
//! [`program_for`] runs a `.cmd`/`.bat` through `cmd /c` and a `.ps1` through
//! `powershell -File`, so the wrapper is invoked the way its author intended
//! instead of being handed to `CreateProcess` as an unopenable file.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use blackbird_ext_abi::{BackendKind, ExtFilePin, ExtensionManifest};

use crate::declarative::DeclarativePack;
use crate::rune::RuneBackend;
use crate::scaffold::native_artifact_name;
use crate::{read_bytes, read_text, sha256_hex, write_bytes, ExtHostError};

/// The manifest file every extension directory carries.
pub const MANIFEST_NAME: &str = "extension.json";

/// The WebAssembly target a `wasm` extension is built for.
///
/// `wasm32-wasip1` (formerly `wasm32-wasi`) is the target with a stable,
/// documented system interface. `wasm32-unknown-unknown` is deliberately not
/// the default: a mod that cannot open a file cannot accidentally make a
/// run's numbers depend on one, but the *author* still needs a target whose
/// expectations `wasmi` meets.
pub const DEFAULT_WASM_TARGET: &str = "wasm32-wasip1";

/// How to build.
#[derive(Debug, Clone)]
pub struct BuildOptions {
    /// `--release`. Off builds into `debug/`, which is only useful while
    /// debugging a mod that traps.
    pub release: bool,
    /// The program that runs cargo: a wrapper script, or plain `cargo`.
    /// Falls back to `BLACKBIRD_CARGO_WRAPPER`, then `cargo`.
    pub cargo: Option<PathBuf>,
    /// `--target-dir`. Absent means cargo's own default (or
    /// `CARGO_TARGET_DIR`).
    pub target_dir: Option<PathBuf>,
    pub wasm_target: String,
    /// `--offline`, for a machine with no registry access.
    pub offline: bool,
    /// Recompute the `extension.json` pins. Off is for a caller that wants to
    /// inspect the artefact first — the report then still carries the digest.
    pub record_pins: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            release: true,
            cargo: None,
            target_dir: None,
            wasm_target: DEFAULT_WASM_TARGET.to_string(),
            offline: false,
            record_pins: true,
        }
    }
}

/// What a build did.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BuildReport {
    pub id: String,
    pub backend: BackendKind,
    pub dir: String,
    /// Path of the module the host will load, when there is one.
    pub artefact: Option<String>,
    pub artefact_sha256: Option<String>,
    pub artefact_bytes: u64,
    pub manifest: String,
    /// True when the pins changed and `extension.json` was rewritten.
    pub manifest_rewritten: bool,
    /// Every pin now in the manifest.
    pub pins: Vec<ExtFilePin>,
    /// The command that was run, for a compiled backend.
    pub command: Option<String>,
    pub duration_ms: u128,
    pub notes: Vec<String>,
}

/// Builds the extension in `dir`.
///
/// The manifest is validated first, so a build never produces an artefact for
/// an extension the host would refuse to load anyway.
pub fn build_extension(dir: &Path, opts: &BuildOptions) -> Result<BuildReport, ExtHostError> {
    let started = Instant::now();
    let manifest_path = dir.join(MANIFEST_NAME);
    let text = read_text(&manifest_path)?;
    let mut manifest =
        ExtensionManifest::from_json_str(&text, &manifest_path.display().to_string())?;
    let entry_name = match (&manifest.backend, &manifest.entry) {
        (BackendKind::Builtin, _) => {
            return Err(ExtHostError::Backend {
                id: manifest.id.clone(),
                backend: "builtin".to_string(),
                reason: "a `builtin` extension is compiled into the host, so there is nothing \
                         to build: this directory should not exist. Remove it, or change its \
                         `backend` to one of `declarative`, `rune`, `wasm`, `native` or \
                         `process`."
                    .to_string(),
            })
        }
        (_, None) => {
            return Err(ExtHostError::Backend {
                id: manifest.id.clone(),
                backend: manifest.backend.as_str().to_string(),
                reason: format!(
                    "{} states no `entry`: a loadable extension names the file the host reads \
                     (for example `\"entry\": \"mod.wasm\"`)",
                    manifest_path.display()
                ),
            })
        }
        (_, Some(entry)) => entry.clone(),
    };
    let entry_path = dir.join(entry_name.replace('/', std::path::MAIN_SEPARATOR_STR));
    let mut notes = Vec::new();
    let mut command_line = None;
    let mut built_path: Option<PathBuf> = None;

    // A declarative pack, a Rune module and a process program are *read*, not
    // produced, so a missing entry is a manifest pointing at nothing. The OS
    // error alone (`os error 2`) names a path but not the field that chose it,
    // so the refusal says which manifest key to fix.
    if matches!(
        manifest.backend,
        BackendKind::Declarative | BackendKind::Rune | BackendKind::Process
    ) && !entry_path.is_file()
    {
        return Err(ExtHostError::Backend {
            id: manifest.id.clone(),
            backend: manifest.backend.as_str().to_string(),
            reason: format!(
                "`entry` names `{entry_name}`, which is not a file at {}: the host reads this \
                 file when the extension loads, so create it or point `entry` at the file you \
                 meant",
                entry_path.display()
            ),
        });
    }

    match manifest.backend {
        BackendKind::Declarative => {
            // Loading the pack *is* validating it: the loader refuses a
            // declaration with no content, a mismatched kind, a kernel that
            // `naga` rejects. Building nothing is the point of a pack.
            let pack = DeclarativePack::load(&manifest, &entry_path)?;
            notes.push(format!(
                "declarative pack validated ({} kernel(s), {} bytes resident)",
                pack.kernel_ids().len(),
                pack.description().map(str::len).unwrap_or(0)
            ));
        }
        BackendKind::Rune => {
            let backend = RuneBackend::load(&manifest, &entry_path)?;
            notes.push(format!(
                "Rune module passed admission; module sha256 {}",
                backend.source_sha256()
            ));
        }
        BackendKind::Process => {
            notes.push(
                "`process` extension: nothing compiled. The child is started when the extension \
                 loads, not when it builds."
                    .to_string(),
            );
        }
        BackendKind::Native | BackendKind::Wasm => {
            let wasm = manifest.backend == BackendKind::Wasm;
            let (program, prefix) = program_for(opts)?;
            let target_dir = opts
                .target_dir
                .clone()
                .or_else(|| std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from));
            let mut args = prefix;
            args.push("build".to_string());
            if opts.release {
                args.push("--release".to_string());
            }
            // Human diagnostics on stderr, machine-readable artefact paths on
            // stdout. Both are needed: the path is not guessable and the
            // operator needs to read the compiler's own words.
            args.push("--message-format".to_string());
            args.push("json-render-diagnostics".to_string());
            if let Some(target_dir) = &target_dir {
                args.push("--target-dir".to_string());
                args.push(target_dir.display().to_string());
            }
            if wasm {
                args.push("--target".to_string());
                args.push(opts.wasm_target.clone());
            }
            if opts.offline {
                args.push("--offline".to_string());
            }
            let rendered = format!(
                "{} {}",
                program.display(),
                args.iter()
                    .map(|a| if a.contains(' ') {
                        format!("\"{a}\"")
                    } else {
                        a.clone()
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            command_line = Some(rendered.clone());
            let output = Command::new(&program)
                .args(&args)
                .current_dir(dir)
                .output()
                .map_err(|e| ExtHostError::Backend {
                    id: manifest.id.clone(),
                    backend: manifest.backend.as_str().to_string(),
                    reason: format!(
                        "could not run `{rendered}`: {e}. On this repository's Windows host, \
                         point BLACKBIRD_CARGO_WRAPPER at `scripts\\cargo-msvc.ps1` or \
                         `bb-tools\\ct.cmd`."
                    ),
                })?;
            let stdout = String::from_utf8_lossy(&output.stdout).to_string();
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            if !output.status.success() {
                return Err(ExtHostError::Backend {
                    id: manifest.id.clone(),
                    backend: manifest.backend.as_str().to_string(),
                    reason: format!(
                        "`{rendered}` failed in {} with {}:\n{}",
                        dir.display(),
                        output.status,
                        tail(&stderr, 40)
                    ),
                });
            }
            let expected = if wasm {
                "mod.wasm".to_string()
            } else {
                native_artifact_name(&manifest.id.replace('.', "_"))
            };
            let produced = artefacts_in(&stdout, wasm);
            built_path = Some(
                choose_artefact(&produced, &entry_name, &expected, wasm).ok_or_else(|| {
                    ExtHostError::Backend {
                        id: manifest.id.clone(),
                        backend: manifest.backend.as_str().to_string(),
                        reason: format!(
                            "`{rendered}` succeeded but produced no {} artefact (cargo \
                             reported: {}). Either the crate's `[lib] crate-type` is not \
                             `cdylib`, or its package name does not match the artefact this \
                             extension expects. cargo's stderr:\n{}",
                            if wasm { "`.wasm`" } else { "dynamic-library" },
                            if produced.is_empty() {
                                "nothing".to_string()
                            } else {
                                produced
                                    .iter()
                                    .map(|p| p.display().to_string())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            },
                            tail(&stderr, 20)
                        ),
                    }
                })?,
            );
            if stderr.contains("warning:") {
                notes.push(
                    "cargo wrote warnings; run the build command yourself to read them in \
                     colour"
                        .to_string(),
                );
            }
        }
        BackendKind::Builtin => unreachable!("handled above"),
    }

    // Copy the artefact to the name the manifest states, so the host reads
    // one path regardless of where cargo put its target tree.
    let mut artefact_sha256 = None;
    let mut artefact_bytes = 0u64;
    if let Some(built) = &built_path {
        let bytes = read_bytes(built)?;
        artefact_bytes = bytes.len() as u64;
        artefact_sha256 = Some(sha256_hex(&bytes));
        if built != &entry_path {
            write_bytes(&entry_path, &bytes)?;
            notes.push(format!(
                "copied {} -> {}",
                built.display(),
                entry_path.display()
            ));
        }
    }
    // A Rune or declarative module *is* its entry file; report its digest so
    // the report always answers "which bytes will the host run".
    if artefact_sha256.is_none() && entry_path.is_file() {
        let bytes = read_bytes(&entry_path)?;
        artefact_bytes = bytes.len() as u64;
        artefact_sha256 = Some(sha256_hex(&bytes));
    }

    // Refresh the pins.
    let mut pins = manifest.files.clone();
    let entry_rel = entry_name.replace('\\', "/");
    if opts.record_pins && entry_path.is_file() {
        pin_file(&mut pins, &entry_rel, &entry_path)?;
    }
    for pin in &manifest.files {
        let path = dir.join(pin.path.replace('/', std::path::MAIN_SEPARATOR_STR));
        if path.is_file() && pin.path != entry_rel {
            if opts.record_pins {
                pin_file(&mut pins, &pin.path, &path)?;
            }
        } else if !path.is_file() {
            notes.push(format!(
                "pinned file `{}` does not exist: the pin is kept as written, but a loader that \
                 verifies it will refuse this extension",
                pin.path
            ));
        }
    }
    pins.sort_by(|a, b| a.path.cmp(&b.path));
    pins.dedup_by(|a, b| a.path == b.path);
    let mut manifest_rewritten = false;
    if opts.record_pins && pins != manifest.files {
        manifest.files = pins.clone();
        let json = manifest.to_json_string()?;
        write_bytes(&manifest_path, format!("{json}\n").as_bytes())?;
        manifest_rewritten = true;
        notes.push(format!(
            "rewrote {} with {} pin(s): the digests are the bytes that were just built",
            manifest_path.display(),
            pins.len()
        ));
    }

    Ok(BuildReport {
        id: manifest.id.clone(),
        backend: manifest.backend,
        dir: dir.display().to_string(),
        artefact: if entry_path.is_file() {
            Some(entry_path.display().to_string())
        } else {
            None
        },
        artefact_sha256,
        artefact_bytes,
        manifest: manifest_path.display().to_string(),
        manifest_rewritten,
        pins,
        command: command_line,
        duration_ms: started.elapsed().as_millis(),
        notes,
    })
}

/// The program that runs cargo, and the arguments it needs before cargo's.
fn program_for(opts: &BuildOptions) -> Result<(PathBuf, Vec<String>), ExtHostError> {
    let chosen = opts
        .cargo
        .clone()
        .or_else(|| std::env::var_os("BLACKBIRD_CARGO_WRAPPER").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("cargo"));
    Ok(match wrapper_kind(&chosen) {
        // A batch file is not an executable image: it needs `cmd /c`.
        WrapperKind::Batch => (
            PathBuf::from("cmd"),
            vec!["/c".to_string(), chosen.display().to_string()],
        ),
        // A PowerShell script likewise, and `-ExecutionPolicy Bypass` keeps a
        // machine whose policy forbids local scripts from turning a build
        // into a permissions puzzle.
        WrapperKind::PowerShell => (
            PathBuf::from("powershell"),
            vec![
                "-NoProfile".to_string(),
                "-ExecutionPolicy".to_string(),
                "Bypass".to_string(),
                "-File".to_string(),
                chosen.display().to_string(),
            ],
        ),
        WrapperKind::Direct => (chosen, Vec::new()),
    })
}

enum WrapperKind {
    Batch,
    PowerShell,
    Direct,
}

fn wrapper_kind(program: &Path) -> WrapperKind {
    if !cfg!(windows) {
        return WrapperKind::Direct;
    }
    match program
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "cmd" | "bat" => WrapperKind::Batch,
        "ps1" => WrapperKind::PowerShell,
        _ => WrapperKind::Direct,
    }
}

/// Every `.wasm` (or dynamic-library) path cargo reported as an artefact.
fn artefacts_in(stdout: &str, wasm: bool) -> Vec<PathBuf> {
    let want: &[&str] = if wasm {
        &["wasm"]
    } else if cfg!(target_os = "windows") {
        &["dll"]
    } else if cfg!(target_os = "macos") {
        &["dylib"]
    } else {
        &["so"]
    };
    let mut out = Vec::new();
    for line in stdout.lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if value.get("reason").and_then(|r| r.as_str()) != Some("compiler-artifact") {
            continue;
        }
        let Some(files) = value.get("filenames").and_then(|f| f.as_array()) else {
            continue;
        };
        for file in files {
            let Some(text) = file.as_str() else { continue };
            let path = PathBuf::from(text);
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if want.contains(&ext.as_str()) {
                out.push(path);
            }
        }
    }
    out
}

/// Picks the artefact this extension should be.
///
/// Prefer the one whose file name is already what the manifest names, then
/// the one matching the package's own artefact name, then the only candidate.
fn choose_artefact(
    produced: &[PathBuf],
    entry_name: &str,
    expected: &str,
    wasm: bool,
) -> Option<PathBuf> {
    let entry_file = Path::new(entry_name)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| entry_name.to_string());
    if let Some(found) = produced
        .iter()
        .find(|p| p.file_name().map(|n| n == entry_file.as_str()).unwrap_or(false))
    {
        return Some(found.clone());
    }
    if let Some(found) = produced
        .iter()
        .find(|p| p.file_name().map(|n| n == expected).unwrap_or(false))
    {
        return Some(found.clone());
    }
    // A `.wasm` build produces exactly one module; taking it is not a guess.
    if wasm && produced.len() == 1 {
        return Some(produced[0].clone());
    }
    None
}

/// Writes or refreshes one pin.
fn pin_file(pins: &mut Vec<ExtFilePin>, rel: &str, path: &Path) -> Result<(), ExtHostError> {
    let bytes = read_bytes(path)?;
    let pin = ExtFilePin {
        path: rel.to_string(),
        sha256: sha256_hex(&bytes),
        size: bytes.len() as u64,
    };
    match pins.iter_mut().find(|p| p.path == rel) {
        Some(slot) => *slot = pin,
        None => pins.push(pin),
    }
    Ok(())
}

/// The last `count` non-empty lines of `text`.
///
/// A cargo failure prints pages of context before the one line that matters,
/// and a report that carries all of it is a report nobody reads.
fn tail(text: &str, count: usize) -> String {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(count);
    let body = lines[start..].join("\n");
    if body.trim().is_empty() {
        "(no output)".to_string()
    } else {
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_ext_abi::{
        CapabilityDecl, CapabilityKind, CapabilityMode, EXT_ABI_VERSION, EXT_SCHEMA_VERSION,
    };

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bb-build-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_manifest(dir: &Path, capability_id: &str) -> ExtensionManifest {
        let manifest = ExtensionManifest {
            schema_version: EXT_SCHEMA_VERSION.to_string(),
            abi_version: EXT_ABI_VERSION,
            id: "user.pack".to_string(),
            name: "Pack".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Declarative,
            entry: Some("pack.json".to_string()),
            capabilities: vec![CapabilityDecl {
                kind: CapabilityKind::AssetPack,
                id: capability_id.to_string(),
                mode: CapabilityMode::Add,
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
        };
        std::fs::write(
            dir.join(MANIFEST_NAME),
            format!("{}\n", manifest.to_json_string().unwrap()),
        )
        .unwrap();
        manifest
    }

    /// Gate: a declarative build validates the pack, reports the digest of the
    /// bytes the host will run, and pins them.
    #[test]
    fn a_declarative_build_validates_pins_and_reports_the_digest() {
        let dir = temp("declarative");
        write_manifest(&dir, "user.pack.table");
        std::fs::write(
            dir.join("pack.json"),
            r#"{"data": {"user.pack.table": {"k": 1}}}"#,
        )
        .unwrap();
        let report = build_extension(&dir, &BuildOptions::default()).unwrap();
        assert_eq!(report.backend, BackendKind::Declarative);
        assert!(report.artefact_sha256.is_some());
        assert_eq!(report.pins.len(), 1);
        assert_eq!(report.pins[0].path, "pack.json");
        assert_eq!(
            report.pins[0].sha256,
            sha256_hex(std::fs::read(dir.join("pack.json")).unwrap().as_slice())
        );
        assert!(report.manifest_rewritten, "the pin is new");
        assert!(report.command.is_none(), "nothing is compiled");

        // A second build finds the pin already correct and rewrites nothing.
        let again = build_extension(&dir, &BuildOptions::default()).unwrap();
        assert!(!again.manifest_rewritten, "{:?}", again.notes);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Gate: a pack the loader would refuse is refused at build, so `build`
    /// succeeding means `load` succeeds.
    #[test]
    fn a_pack_the_loader_would_refuse_does_not_build() {
        let dir = temp("badpack");
        write_manifest(&dir, "user.pack.table");
        std::fs::write(dir.join("pack.json"), r#"{"data": {}}"#).unwrap();
        let err = build_extension(&dir, &BuildOptions::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("user.pack.table"), "{err}");
        // The pack's own message names the sections an `asset_pack` may live
        // in, so the assertion follows the loader rather than a copy of it.
        assert!(err.contains("no `color_maps/data` entry"), "{err}");
        assert!(err.contains("needs content"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_missing_entry_file_is_refused_by_path() {
        let dir = temp("missing");
        write_manifest(&dir, "user.pack.table");
        let err = build_extension(&dir, &BuildOptions::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("pack.json"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_builtin_manifest_has_nothing_to_build_and_says_so() {
        let dir = temp("builtin");
        let manifest = ExtensionManifest {
            schema_version: EXT_SCHEMA_VERSION.to_string(),
            abi_version: EXT_ABI_VERSION,
            id: "builtin.core".to_string(),
            name: "Core".to_string(),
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
        std::fs::write(
            dir.join(MANIFEST_NAME),
            format!("{}\n", manifest.to_json_string().unwrap()),
        )
        .unwrap();
        let err = build_extension(&dir, &BuildOptions::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("compiled into the host"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_values_artefact_line_is_read_and_a_foreign_one_is_not() {
        let dll = if cfg!(target_os = "windows") {
            "mod.dll"
        } else if cfg!(target_os = "macos") {
            "libmod.dylib"
        } else {
            "libmod.so"
        };
        let line = format!(
            r#"{{"reason":"compiler-artifact","filenames":["/t/{}","/t/libmod.rlib"]}}"#,
            dll.replace('\\', "\\\\")
        );
        let found = artefacts_in(&line, false);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].to_string_lossy().ends_with(dll));
        // A WASM build reads `.wasm`, not the host's own library extension.
        let wasm_line = r#"{"reason":"compiler-artifact","filenames":["/t/mod.wasm"]}"#;
        assert_eq!(artefacts_in(wasm_line, true).len(), 1);
        assert!(artefacts_in(wasm_line, false).is_empty());
        // Non-artifact lines and junk are skipped rather than fatal.
        assert!(artefacts_in("Compiling foo v0.1.0\nnot json\n", false).is_empty());
    }

    #[test]
    fn the_manifest_name_wins_over_the_packaged_one() {
        let a = PathBuf::from("/t/release/user_pack.dll");
        let b = PathBuf::from("/t/release/other.dll");
        let picked = choose_artefact(&[b.clone(), a.clone()], "user_pack.dll", "user_pack.dll", false);
        assert_eq!(picked, Some(a));
        assert_eq!(
            choose_artefact(std::slice::from_ref(&b), "mod.dll", "user_pack.dll", false),
            None,
            "an artefact that is neither the entry nor the package is a refusal, not a guess"
        );
        // One `.wasm` is unambiguous.
        assert_eq!(
            choose_artefact(std::slice::from_ref(&b), "mod.wasm", "mod.wasm", true),
            Some(b)
        );
    }

    #[test]
    fn the_tail_keeps_the_last_lines_and_never_returns_empty_text() {
        assert_eq!(tail("a\nb\n\nc\n", 2), "b\nc");
        assert_eq!(tail("only\n", 5), "only");
        assert_eq!(tail("", 5), "(no output)");
        assert_eq!(tail("\n\n", 5), "(no output)");
    }

    #[test]
    fn a_wrapper_is_invoked_through_its_own_interpreter() {
        if cfg!(windows) {
            let (program, prefix) = program_for(&BuildOptions {
                cargo: Some(PathBuf::from(r"F:\bb-tools\ct.cmd")),
                ..BuildOptions::default()
            })
            .unwrap();
            assert_eq!(program, PathBuf::from("cmd"));
            assert_eq!(prefix[0], "/c");
            let (program, prefix) = program_for(&BuildOptions {
                cargo: Some(PathBuf::from(r"scripts\cargo-msvc.ps1")),
                ..BuildOptions::default()
            })
            .unwrap();
            assert_eq!(program, PathBuf::from("powershell"));
            assert!(prefix.iter().any(|a| a == "-File"));
        }
        let (program, prefix) = program_for(&BuildOptions {
            cargo: Some(PathBuf::from("cargo")),
            ..BuildOptions::default()
        })
        .unwrap();
        assert_eq!(program, PathBuf::from("cargo"));
        assert!(prefix.is_empty());
    }
}
