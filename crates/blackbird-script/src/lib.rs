//! Sandboxed Rune scripting layer for Project Blackbird (Phase 1.5).
//!
//! Architecture:
//! - Scripts drive `blackbird-core`, `blackbird-solvers`, and `blackbird-data` through a vetted
//!   `rune::Module` surface (`scene`, `run`, `sweep`, `data`, `log`, `math`).
//! - No `std::fs`, `std::process`, `std::net`, env, or raw GPU/WGSL access is exposed.
//! - `std::io::print` / `println` / `dbg` are not installed either: the host is built with
//!   `Context::with_config(false)`, so a script cannot write to stdout behind the JSON contract.
//!   Use `log::info` / `log::warn`, which are captured in `ScriptOutcome.logs`.
//! - Instruction budget, Rune-heap memory limit, and wall-clock timeout are enforced by the host.
//!
//! # Sandbox limits, stated plainly
//!
//! Rust cannot kill a running thread. When the wall-clock timeout fires, `run_script` returns
//! `ScriptError::Timeout` and drops the host handle, but the worker thread keeps running until its
//! next VM instruction budget check (which is bounded by `instruction_budget`) or until it returns.
//! A timed-out script therefore cannot corrupt state or block the caller, but it can consume CPU
//! briefly after the timeout. Native functions that call long solves also cannot be interrupted
//! mid-call; the deadline is only checked between them.

pub mod design_study;
pub mod host;
pub mod module;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use blackbird_core::scene::sha256_hex;
use blackbird_core::{CaseScene, JournalEntry};
use rune::termcolor::{ColorChoice, StandardStream};
use rune::{Context, Diagnostics, Source, Sources, ToTypeHash, Unit, Vm};
use serde::{Deserialize, Serialize};

pub use design_study::{
    load_design_study_file, run_design_study, run_design_study_file, run_design_study_with_hook,
    StudyError, StudyReport, StudySample,
};
pub use host::{ScriptConfig, ScriptError, ScriptHostState};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdmissionReport {
    pub valid: bool,
    pub script_sha256: String,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptOutcome {
    pub script_sha256: String,
    pub scene_hash: Option<String>,
    pub results_hash: Option<String>,
    pub elapsed_ms: u128,
    pub run_ids: Vec<String>,
    pub journal_entries: Vec<JournalEntry>,
    pub logs: Vec<String>,
    pub return_value: serde_json::Value,
}

/// Serializes a Rune return value to JSON, refusing non-finite floats
/// by name (adversarial cycle 8). `serde_json::to_value` maps NaN/inf
/// to `null`, so `pub fn main() { 0.0/0.0 }`, `{ 1.0/0.0 }` and
/// `{ }` all reported `return_value: null` under a success label —
/// a non-finite headline indistinguishable from unit. This wrapper
/// forwards to serde_json's value serializer and intercepts every
/// f32/f64, at any nesting depth.
fn script_return_to_json(val: &rune::Value) -> Result<serde_json::Value, ScriptError> {
    use serde::ser::{
        Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
        SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
    };

    type Err = serde_json::Error;

    fn finite(v: f64) -> Result<f64, Err> {
        if v.is_finite() {
            Ok(v)
        } else {
            Err(serde::ser::Error::custom(format!(
                "script return value contains a non-finite number ({v}); \
                 JSON cannot represent it and it must not be reported as null"
            )))
        }
    }

    struct Finite;

    macro_rules! forward {
        ($($name:ident($ty:ty)),* $(,)?) => {$(
            fn $name(self, v: $ty) -> Result<serde_json::Value, Err> {
                serde_json::value::Serializer.$name(v)
            }
        )*};
    }

    impl Serializer for Finite {
        type Ok = serde_json::Value;
        type Error = Err;
        type SerializeSeq = FiniteSeq;
        type SerializeTuple = FiniteSeq;
        type SerializeTupleStruct = FiniteSeq;
        type SerializeTupleVariant = FiniteSeq;
        type SerializeMap = FiniteMap;
        type SerializeStruct = FiniteMap;
        type SerializeStructVariant = FiniteMap;

        forward!(
            serialize_bool(bool),
            serialize_i8(i8),
            serialize_i16(i16),
            serialize_i32(i32),
            serialize_i64(i64),
            serialize_u8(u8),
            serialize_u16(u16),
            serialize_u32(u32),
            serialize_u64(u64),
            serialize_char(char),
            serialize_str(&str),
            serialize_bytes(&[u8])
        );

        fn serialize_f32(self, v: f32) -> Result<Self::Ok, Err> {
            serde_json::value::Serializer.serialize_f64(finite(v as f64)?)
        }
        fn serialize_f64(self, v: f64) -> Result<Self::Ok, Err> {
            serde_json::value::Serializer.serialize_f64(finite(v)?)
        }
        fn serialize_none(self) -> Result<Self::Ok, Err> {
            serde_json::value::Serializer.serialize_none()
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<Self::Ok, Err> {
            v.serialize(Finite)
        }
        fn serialize_unit(self) -> Result<Self::Ok, Err> {
            serde_json::value::Serializer.serialize_unit()
        }
        fn serialize_unit_struct(self, name: &'static str) -> Result<Self::Ok, Err> {
            serde_json::value::Serializer.serialize_unit_struct(name)
        }
        fn serialize_unit_variant(
            self,
            name: &'static str,
            idx: u32,
            variant: &'static str,
        ) -> Result<Self::Ok, Err> {
            serde_json::value::Serializer.serialize_unit_variant(name, idx, variant)
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            v: &T,
        ) -> Result<Self::Ok, Err> {
            v.serialize(Finite)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
            v: &T,
        ) -> Result<Self::Ok, Err> {
            let mut map = serde_json::Map::new();
            map.insert(variant.to_string(), v.serialize(Finite)?);
            Ok(serde_json::Value::Object(map))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<FiniteSeq, Err> {
            Ok(FiniteSeq {
                items: Vec::with_capacity(len.unwrap_or(0)),
                variant: None,
            })
        }
        fn serialize_tuple(self, len: usize) -> Result<FiniteSeq, Err> {
            self.serialize_seq(Some(len))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<FiniteSeq, Err> {
            self.serialize_seq(Some(len))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<FiniteSeq, Err> {
            Ok(FiniteSeq {
                items: Vec::with_capacity(len),
                variant: Some(variant),
            })
        }
        fn serialize_map(self, _len: Option<usize>) -> Result<FiniteMap, Err> {
            Ok(FiniteMap {
                map: serde_json::Map::new(),
                key: None,
                variant: None,
            })
        }
        fn serialize_struct(self, _name: &'static str, len: usize) -> Result<FiniteMap, Err> {
            self.serialize_map(Some(len))
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<FiniteMap, Err> {
            let mut m = self.serialize_map(Some(len))?;
            m.variant = Some(variant);
            Ok(m)
        }
    }

    struct FiniteSeq {
        items: Vec<serde_json::Value>,
        variant: Option<&'static str>,
    }
    impl SerializeSeq for FiniteSeq {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Err> {
            self.items.push(v.serialize(Finite)?);
            Ok(())
        }
        fn end(self) -> Result<Self::Ok, Err> {
            let arr = serde_json::Value::Array(self.items);
            Ok(match self.variant {
                Some(variant) => {
                    let mut map = serde_json::Map::new();
                    map.insert(variant.to_string(), arr);
                    serde_json::Value::Object(map)
                }
                None => arr,
            })
        }
    }
    impl SerializeTuple for FiniteSeq {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Err> {
            SerializeSeq::serialize_element(self, v)
        }
        fn end(self) -> Result<Self::Ok, Err> {
            SerializeSeq::end(self)
        }
    }
    impl SerializeTupleStruct for FiniteSeq {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Err> {
            SerializeSeq::serialize_element(self, v)
        }
        fn end(self) -> Result<Self::Ok, Err> {
            SerializeSeq::end(self)
        }
    }
    impl SerializeTupleVariant for FiniteSeq {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Err> {
            SerializeSeq::serialize_element(self, v)
        }
        fn end(self) -> Result<Self::Ok, Err> {
            SerializeSeq::end(self)
        }
    }

    struct FiniteMap {
        map: serde_json::Map<String, serde_json::Value>,
        key: Option<String>,
        variant: Option<&'static str>,
    }
    impl FiniteMap {
        fn finish(self) -> serde_json::Value {
            let obj = serde_json::Value::Object(self.map);
            match self.variant {
                Some(variant) => {
                    let mut map = serde_json::Map::new();
                    map.insert(variant.to_string(), obj);
                    serde_json::Value::Object(map)
                }
                None => obj,
            }
        }
    }
    impl FiniteMap {
        fn insert(&mut self, key: String, value: serde_json::Value) {
            self.map.insert(key, value);
        }
    }
    impl SerializeMap for FiniteMap {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), Err> {
            // Keys go through the same finite check, then must be
            // strings (JSON object keys), as serde_json requires.
            let key = k.serialize(Finite)?;
            self.key = Some(match key {
                serde_json::Value::String(s) => s,
                other => {
                    return Err(serde::ser::Error::custom(format!(
                        "script return value object key {other} is not a string"
                    )))
                }
            });
            Ok(())
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Err> {
            let key = self
                .key
                .take()
                .ok_or_else(|| serde::ser::Error::custom("map value without a key"))?;
            let value = v.serialize(Finite)?;
            self.insert(key, value);
            Ok(())
        }
        fn end(self) -> Result<Self::Ok, Err> {
            Ok(self.finish())
        }
    }
    impl SerializeStruct for FiniteMap {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), Err> {
            let value = v.serialize(Finite)?;
            self.insert(key.to_string(), value);
            Ok(())
        }
        fn end(self) -> Result<Self::Ok, Err> {
            Ok(self.finish())
        }
    }
    impl SerializeStructVariant for FiniteMap {
        type Ok = serde_json::Value;
        type Error = Err;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), Err> {
            SerializeStruct::serialize_field(self, key, v)
        }
        fn end(self) -> Result<Self::Ok, Err> {
            SerializeStruct::end(self)
        }
    }

    val.serialize(Finite)
        .map_err(|e| ScriptError::Runtime(e.to_string()))
}

fn build_context(host: host::SharedHost) -> Result<Context, ScriptError> {
    // `false` = do not install `std::io::print/println/dbg`. Results go to stdout as JSON only,
    // and scripts log through `log::info` / `log::warn` instead.
    let mut context = Context::with_config(false)
        .map_err(|e| ScriptError::Runtime(format!("failed to create Rune context: {e}")))?;
    let modules = module::build_blackbird_modules(host)
        .map_err(|e| ScriptError::Runtime(format!("failed to build Blackbird Rune modules: {e}")))?;
    for m in modules {
        context
            .install(m)
            .map_err(|e| ScriptError::Runtime(format!("failed to install Rune module: {e}")))?;
    }
    Ok(context)
}

/// Formats a Rune script using Rune 0.14.2's built-in formatter.
pub fn format_script(source: &str) -> Result<String, ScriptError> {
    // Syntax gate first (see the diagnostics note below): the formatter's
    // own parser is error-tolerant and reports no error for input it
    // silently repaired, so parse strictly before formatting anything.
    rune::parse::parse_all::<rune::ast::File>(source, rune::SourceId::EMPTY, false).map_err(
        |e| {
            ScriptError::AdmissionFailed(format!(
                "script does not parse, refusing to format it: {e}"
            ))
        },
    )?;
    let mut sources = Sources::new();
    sources
        .insert(Source::memory(source).map_err(|e| ScriptError::Runtime(e.to_string()))?)
        .map_err(|e| ScriptError::Runtime(e.to_string()))?;
    let mut diagnostics = Diagnostics::new();
    let formatted = rune::fmt::prepare(&sources)
        .with_diagnostics(&mut diagnostics)
        .format()
        .map_err(|e| ScriptError::AdmissionFailed(format!("format failed: {e}")))?;
    // The formatter is error-tolerant: `pub fn main( { 7 }` formatted
    // "successfully" into a different, valid script and the CLI wrote it
    // over the user's file claiming `formatted: true`. A script the
    // parser rejects is refused here, with the diagnostics, and the
    // caller never writes anything.
    if diagnostics.has_error() {
        let mut buf = Vec::new();
        {
            let mut writer = rune::termcolor::NoColor::new(&mut buf);
            let _ = diagnostics.emit(&mut writer, &sources);
        }
        let text = String::from_utf8_lossy(&buf).trim().to_string();
        return Err(ScriptError::AdmissionFailed(format!(
            "script does not parse, refusing to format it: {text}"
        )));
    }
    let (_, out) = formatted
        .into_iter()
        .next()
        .ok_or_else(|| ScriptError::Runtime("formatter produced no output".to_string()))?;
    Ok(out.to_string())
}

/// Why `unit` has no callable entry point, or `None` if it does.
///
/// `run_script` calls `vm.call(["main"], ())`, which only resolves a
/// top-level `pub fn main`. Admission used to compile-check only, so a
/// private `fn main` (or no `main` at all) passed `script.check` as
/// valid and then failed at run time with Rune's `Missing entry
/// 'main' with hash '0x…'` — a hash, not a remedy. The compiled unit
/// is the authority: its debug info lists the functions the VM can
/// enter by hash, and the entry hash is computed exactly as
/// `vm.call(["main"], …)` computes it. The source scan below only
/// chooses the wording of the refusal (private vs missing);
/// it never overrides the unit, except when the unit carries no
/// debug info at all, where a top-level `pub fn main` in the source
/// is the best evidence available.
fn entry_point_problem(unit: &Unit, source: &str) -> Option<String> {
    let entry_hash = ["main"].to_type_hash();
    let scan = scan_main_declaration(source);
    match unit.debug_info() {
        Some(debug) if debug.functions.contains_key(&entry_hash) => return None,
        None if scan == MainDecl::Public => return None,
        _ => {}
    }
    Some(match scan {
        MainDecl::Private => "script entry point `main` is private: the host calls \
             `pub fn main`, so change `fn main` to `pub fn main`"
            .to_string(),
        MainDecl::Public => "script declares `pub fn main` but the compiled unit \
             has no callable `main` entry (is it nested inside a `mod`?); declare \
             `pub fn main()` at the top level"
            .to_string(),
        MainDecl::Missing => "script has no entry point: the host calls `main` and \
             nothing else, so add a top-level `pub fn main() { ... }`"
            .to_string(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MainDecl {
    /// `pub fn main` or `pub async fn main` (the VM drives an async
    /// entry point to completion; verified live, log + return value).
    Public,
    /// `fn main` / `async fn main` without `pub`.
    Private,
    Missing,
}

/// Classifies the top-level `main` declaration in `source`, for
/// [`entry_point_problem`]'s message. Comments and string/template
/// literals are blanked first so a `fn main` mentioned in prose or a
/// log line does not count, and only brace depth 0 counts, so a
/// `pub fn main` inside a `mod` or `impl` is not the entry point.
fn scan_main_declaration(source: &str) -> MainDecl {
    let blanked = blank_comments_and_strings(source);
    let mut depth = 0i32;
    let mut prev: Vec<&str> = Vec::new();
    let mut found = MainDecl::Missing;
    for tok in blanked.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '{' || c == '}')) {
        // Braces can be glued to identifiers (`main(){`); peel them
        // off as their own tokens in order.
        let mut rest = tok;
        loop {
            if rest.is_empty() {
                break;
            }
            let (piece, tail) = if let Some(t) = rest.strip_prefix('{') {
                ("{", t)
            } else if let Some(t) = rest.strip_prefix('}') {
                ("}", t)
            } else {
                let end = rest.find(['{', '}']).unwrap_or(rest.len());
                (&rest[..end], &rest[end..])
            };
            rest = tail;
            match piece {
                "{" => depth += 1,
                "}" => depth -= 1,
                "main" if depth == 0 => {
                    let decl = match prev.as_slice() {
                        [.., "pub", "fn"] | [.., "pub", "async", "fn"] => MainDecl::Public,
                        [.., "async", "fn"] | [.., "fn"] => MainDecl::Private,
                        _ => MainDecl::Missing,
                    };
                    // A public declaration anywhere at top level wins
                    // over an earlier private/async mention (there can
                    // be only one real `main`; the rest are calls).
                    if decl == MainDecl::Public {
                        return decl;
                    }
                    if decl != MainDecl::Missing && found == MainDecl::Missing {
                        found = decl;
                    }
                }
                _ => {}
            }
            if piece != "{" && piece != "}" {
                prev.push(piece);
                if prev.len() > 3 {
                    prev.remove(0);
                }
            }
        }
    }
    found
}

/// Replaces comment and string/template-literal contents with spaces
/// (newlines kept), so token scans see code only. Rune literals:
/// `"..."` with `\` escapes and `` `...${...}` `` templates; a
/// template is blanked whole, interpolation included — a `fn main`
/// spelled inside `${}` is an expression, never a declaration.
fn blank_comments_and_strings(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        let (next, blank) = if source[i..].starts_with("//") {
            let end = source[i..].find('\n').map(|p| i + p).unwrap_or(bytes.len());
            (end, true)
        } else if source[i..].starts_with("/*") {
            let end = source[i + 2..]
                .find("*/")
                .map(|p| i + 2 + p + 2)
                .unwrap_or(bytes.len());
            (end, true)
        } else if bytes[i] == b'"' || bytes[i] == b'`' {
            let quote = bytes[i];
            let mut j = i + 1;
            while j < bytes.len() {
                if bytes[j] == b'\\' {
                    j += 2;
                    continue;
                }
                if bytes[j] == quote {
                    j += 1;
                    break;
                }
                j += 1;
            }
            (j.min(bytes.len()), true)
        } else {
            let ch_len = source[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            (i + ch_len, false)
        };
        if blank {
            for c in source[i..next].chars() {
                out.push(if c == '\n' { '\n' } else { ' ' });
            }
        } else {
            out.push_str(&source[i..next]);
        }
        i = next;
    }
    out
}

/// Admission check: parses and compiles `source` against the vetted Blackbird context
/// WITHOUT executing it.
///
/// A refused script — syntax error, unexposed module (e.g. `std::fs`),
/// or no callable `pub fn main` entry point — is a *report*, not an
/// error: `Ok(AdmissionReport { valid: false, diagnostics })`, so a
/// caller asking "is this admissible, and if not, why?" reads the
/// answer as data instead of parsing an error string. `Err` is kept
/// for failures that are not the script's fault (the host context
/// itself could not be built). Callers that must not proceed on a
/// refused script — CLI `script check`'s exit code, `script.run`
/// submission — check `report.valid` themselves.
/// Largest Rune source admitted (adversarial cycle 9). Admission
/// compiles the source; an unbounded source (a 20 MiB comment
/// was accepted) is unbounded compile memory/time before any
/// instruction budget applies. 1 MiB is orders past every
/// example script.
pub const MAX_SCRIPT_SOURCE_BYTES: usize = 1024 * 1024;

pub fn check_script(source: &str) -> Result<AdmissionReport, ScriptError> {
    let script_sha256 = sha256_hex(source.as_bytes());
    if source.len() > MAX_SCRIPT_SOURCE_BYTES {
        return Ok(AdmissionReport {
            valid: false,
            script_sha256,
            diagnostics: vec![format!(
                "script source is {} bytes, past the {MAX_SCRIPT_SOURCE_BYTES} byte \
                 admission budget; split the script or generate its data at runtime",
                source.len()
            )],
        });
    }
    let refused = |diagnostics: Vec<String>| AdmissionReport {
        valid: false,
        script_sha256: script_sha256.clone(),
        diagnostics,
    };
    let dummy_host = Arc::new(Mutex::new(ScriptHostState::new(
        ScriptConfig::default(),
        script_sha256.clone(),
        None,
    )));
    let context = build_context(dummy_host)?;

    let mut sources = Sources::new();
    let inserted = Source::memory(source)
        .map_err(|e| e.to_string())
        .and_then(|src| sources.insert(src).map_err(|e| e.to_string()));
    if let Err(e) = inserted {
        return Ok(refused(vec![e]));
    }

    let mut diagnostics = Diagnostics::new();
    let result = rune::prepare(&mut sources)
        .with_context(&context)
        .with_diagnostics(&mut diagnostics)
        .build();

    let mut diag_msgs = Vec::new();
    if diagnostics.has_error() || result.is_err() {
        let mut buf = Vec::new();
        {
            let mut writer = rune::termcolor::NoColor::new(&mut buf);
            let _ = diagnostics.emit(&mut writer, &sources);
        }
        let text = String::from_utf8_lossy(&buf).trim().to_string();
        if !text.is_empty() {
            diag_msgs.push(text);
        } else if let Err(e) = &result {
            diag_msgs.push(e.to_string());
        }
        return Ok(refused(diag_msgs));
    }

    // Compiles is not the same as runnable: without a callable
    // `pub fn main` the script can never execute, so admission
    // refuses it here, naming the fix, instead of letting `run`
    // discover it as a missing-entry hash.
    if let Ok(unit) = &result {
        if let Some(problem) = entry_point_problem(unit, source) {
            return Ok(refused(vec![problem]));
        }
    }

    Ok(AdmissionReport {
        valid: true,
        script_sha256,
        diagnostics: diag_msgs,
    })
}

/// Runs `main()` of a Rune script inside an isolated worker thread with instruction budget
/// and wall-clock timeout enforcement.
pub fn run_script(
    source: &str,
    initial_scene: Option<CaseScene>,
    cfg: &ScriptConfig,
) -> Result<ScriptOutcome, ScriptError> {
    let t0 = Instant::now();
    if source.len() > MAX_SCRIPT_SOURCE_BYTES {
        return Err(ScriptError::AdmissionFailed(format!(
            "script source is {} bytes, past the {MAX_SCRIPT_SOURCE_BYTES} byte \
             admission budget",
            source.len()
        )));
    }
    let script_sha256 = sha256_hex(source.as_bytes());
    let host = Arc::new(Mutex::new(ScriptHostState::new(
        cfg.clone(),
        script_sha256.clone(),
        initial_scene,
    )));
    let context = build_context(host.clone())?;

    let mut sources = Sources::new();
    sources
        .insert(Source::memory(source).map_err(|e| ScriptError::AdmissionFailed(e.to_string()))?)
        .map_err(|e| ScriptError::AdmissionFailed(e.to_string()))?;

    let mut diagnostics = Diagnostics::new();
    let unit = rune::prepare(&mut sources)
        .with_context(&context)
        .with_diagnostics(&mut diagnostics)
        .build()
        .map_err(|e| {
            let mut out = StandardStream::stderr(ColorChoice::Never);
            let _ = diagnostics.emit(&mut out, &sources);
            ScriptError::AdmissionFailed(e.to_string())
        })?;

    if diagnostics.has_error() {
        return Err(ScriptError::AdmissionFailed(
            "compilation produced diagnostics errors".to_string(),
        ));
    }

    // Same entry-point gate as admission, so a direct `run` of a
    // private-`main` script gets the remedy instead of Rune's
    // `Missing entry 'main' with hash '0x…'` runtime error.
    if let Some(problem) = entry_point_problem(&unit, source) {
        return Err(ScriptError::AdmissionFailed(problem));
    }

    let runtime = Arc::new(
        context
            .runtime()
            .map_err(|e| ScriptError::Runtime(e.to_string()))?,
    );
    let unit = Arc::new(unit);
    let budget_limit = cfg.instruction_budget;
    let memory_limit = cfg.memory_limit_bytes;
    let timeout_ms = cfg.wall_clock_timeout_ms;

    let (tx, rx) = std::sync::mpsc::channel::<Result<serde_json::Value, ScriptError>>();
    std::thread::spawn(move || {
        let mut vm = Vm::new(runtime, unit);
        // Two independent Rune limits: per-instruction budget and the Rune-heap memory cap.
        // Both are real VM-level wrappers, not host bookkeeping.
        let call_res = rune::runtime::budget::with(
            budget_limit,
            rune::alloc::limit::with(memory_limit, || vm.call(["main"], ())),
        )
        .call();
        let mapped = match call_res {
            // Non-finite floats refuse by name instead of serializing
            // as null (adversarial cycle 8); other unserializable
            // returns keep the previous null fallback.
            Ok(val) => match script_return_to_json(&val) {
                Ok(v) => Ok(v),
                Err(e) if e.to_string().contains("non-finite") => Err(e),
                Err(_) => Ok(serde_json::Value::Null),
            },
            Err(vm_err) => {
                let msg = vm_err.to_string();
                // Host budget refusals (log/point, cycle 10) carry
                // their own remedy; the generic "budget" substring
                // match below would mislabel them instruction_budget.
                if msg.contains("log budget") || msg.contains("point budget") {
                    Err(ScriptError::Runtime(msg))
                } else if msg.contains("Halted") || msg.contains("limited") || msg.contains("budget") {
                    Err(ScriptError::BudgetExceeded {
                        limit_kind: "instruction_budget".to_string(),
                        limit: budget_limit.to_string(),
                    })
                } else if msg.contains("memory") || msg.contains("allocat") {
                    Err(ScriptError::BudgetExceeded {
                        limit_kind: "memory_limit_bytes".to_string(),
                        limit: memory_limit.to_string(),
                    })
                } else if msg.contains("wall-clock timeout") {
                    Err(ScriptError::Timeout { timeout_ms })
                } else {
                    Err(ScriptError::Runtime(msg))
                }
            }
        };
        let _ = tx.send(mapped);
    });

    let ret_val = rx
        .recv_timeout(Duration::from_millis(timeout_ms))
        .map_err(|_| ScriptError::Timeout { timeout_ms })??;

    let guard = host
        .lock()
        .map_err(|e| ScriptError::Runtime(e.to_string()))?;
    let scene_hash = guard
        .active_scene
        .as_ref()
        .and_then(|s| s.canonical_hash().ok());

    Ok(ScriptOutcome {
        script_sha256,
        scene_hash,
        results_hash: guard.last_results_hash.clone(),
        elapsed_ms: t0.elapsed().as_millis(),
        run_ids: guard.run_order.clone(),
        journal_entries: guard.journal.clone(),
        logs: guard.logs.clone(),
        return_value: ret_val,
    })
}
