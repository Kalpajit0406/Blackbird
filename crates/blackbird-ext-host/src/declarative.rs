//! The `declarative` backend: a JSON asset pack.
//!
//! No code runs. A pack declares UI panels, 3D overlays, colour maps,
//! reference data, WGSL kernels and fixed capability answers, and the host
//! renders, serves or validates each one with its own code. That makes it
//! the safest backend and the fastest to load — the whole pack is parsed
//! and validated in a single pass, and nothing in it can loop, allocate or
//! trap.
//!
//! # Why it exists
//!
//! Most mods are *data*: a material table, a published drag polar, a colour
//! ramp, a small kernel that post-processes a field, a panel that draws the
//! integral of one. Requiring a Rust toolchain and a `.dll` for that would
//! make the easy case the hard one.
//!
//! # What is validated at load
//!
//! - every [`UiSpec`] (`UiSpec::validate`), every [`UiOverlayOutput`]
//!   (`UiOverlayOutput::validate`), every colour map (exactly 256 RGBA
//!   entries), and every WGSL kernel through `naga` — a kernel that does
//!   not parse or does not validate is refused with its line and column,
//!   not queued for the GPU to reject at dispatch.
//!
//! A pack that declares a capability it cannot answer is refused at load,
//! so `ext load` succeeding means every declared address answers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blackbird_ext_abi::{
    BackendKind, CapabilityKind, ExtensionManifest, UiOverlayOutput, UiSpec,
};
use serde::{Deserialize, Serialize};

use crate::registry::{ExtensionBackend, InvokeContext};
use crate::{read_text, ExtHostError};

/// One WGSL kernel a pack contributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelRecord {
    /// Either inline WGSL (`wgsl`) or a file beside the pack (`file`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wgsl: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default = "default_entry_point")]
    pub entry_point: String,
    /// Dispatch workgroup size, `[x, y, z]`. `[1, 1, 1]` when absent.
    #[serde(default = "default_workgroup")]
    pub workgroup: [u32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

fn default_entry_point() -> String {
    "main".to_string()
}

fn default_workgroup() -> [u32; 3] {
    [1, 1, 1]
}

impl KernelRecord {
    /// The kernel's WGSL: inline (`wgsl`) or read from `file` beside the pack.
    ///
    /// Returns the *reason* rather than an `ExtHostError`, because this type
    /// does not know which extension it belongs to: a caller that built the
    /// error here could only fill the id with an empty string, and a refusal
    /// reading ``for `` ` `` names nothing an operator can act on. `validate`
    /// wraps these reasons with [`DeclarativePack::bad`], which knows the id.
    ///
    /// The record is never rewritten, so `ext inspect` shows the `file` the
    /// author wrote. Rewriting it — `file` kept, `wgsl` filled in from the
    /// file — made this function refuse its own resolved state as "states both
    /// `wgsl` and `file`", so **every** `file`-only kernel failed to load.
    pub fn resolve_source(&self, dir: &Path) -> Result<String, String> {
        match (&self.wgsl, &self.file) {
            (Some(src), None) => Ok(src.clone()),
            (Some(_), Some(_)) => {
                Err("kernel states both `wgsl` and `file`: give one, not both".to_string())
            }
            (None, None) => {
                Err("kernel states neither `wgsl` nor `file`: it has no source".to_string())
            }
            (None, Some(file)) => {
                if file.starts_with('/') || file.contains("..") {
                    return Err(format!(
                        "`file` is `{file}`: a kernel file must name a path inside the \
                         extension directory"
                    ));
                }
                read_text(&dir.join(file))
                    .map_err(|e| format!("`file` is `{file}`, which could not be read: {e}"))
            }
        }
    }
}

/// The on-disk `pack.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclarativePackFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// `decl id -> UiSpec`. Kind must be `ui_panel`.
    #[serde(default)]
    pub ui: BTreeMap<String, UiSpec>,
    /// `decl id -> overlay`. Kind must be `viewport_overlay`.
    #[serde(default)]
    pub overlays: BTreeMap<String, UiOverlayOutput>,
    /// `decl id -> kernel`. Kind must be `gpu_kernel`.
    #[serde(default)]
    pub kernels: BTreeMap<String, KernelRecord>,
    /// `decl id -> 256 RGBA entries`. Kind is `asset_pack`.
    #[serde(default, rename = "color_maps")]
    pub color_maps: BTreeMap<String, Vec<[u8; 4]>>,
    /// `decl id -> arbitrary JSON`. Kind is `asset_pack`, `data_connector`
    /// or `mcp_tool`; the value is handed back unchanged except for the
    /// `"$args"` substitution.
    #[serde(default)]
    pub data: BTreeMap<String, serde_json::Value>,
    /// Fixed answers for any kind, keyed by decl id.
    ///
    /// An object may contain the string `"$args"` anywhere, which the host
    /// replaces with the call's argument object. That is the whole
    /// "programming language" of this backend: enough to forward a
    /// parameter, and not enough to hide a computation.
    #[serde(default)]
    pub capabilities: BTreeMap<String, serde_json::Value>,
}

/// A loaded pack.
pub struct DeclarativePack {
    ext_id: String,
    dir: PathBuf,
    file: DeclarativePackFile,
    /// `decl id -> kind`, from the manifest, so an answer is dispatched by
    /// the kind the manifest declared rather than guessed from the key.
    kinds: BTreeMap<String, CapabilityKind>,
    resident_bytes: u64,
}

impl std::fmt::Debug for DeclarativePack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeclarativePack")
            .field("ext_id", &self.ext_id)
            .field("declared", &self.kinds.len())
            .finish_non_exhaustive()
    }
}

impl DeclarativePack {
    pub fn load(
        manifest: &ExtensionManifest,
        entry: &Path,
    ) -> Result<Self, ExtHostError> {
        let text = read_text(entry)?;
        let file: DeclarativePackFile =
            serde_json::from_str(&text).map_err(|e| ExtHostError::Backend {
                id: manifest.id.clone(),
                backend: "declarative".to_string(),
                reason: format!("{}: {e}", entry.display()),
            })?;
        let dir = entry
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut kinds = BTreeMap::new();
        for cap in &manifest.capabilities {
            kinds.insert(cap.id.clone(), cap.kind);
        }
        let mut pack = Self {
            ext_id: manifest.id.clone(),
            dir,
            file,
            kinds,
            resident_bytes: text.len() as u64,
        };
        pack.validate()?;
        Ok(pack)
    }

    fn bad(&self, reason: impl Into<String>) -> ExtHostError {
        ExtHostError::Backend {
            id: self.ext_id.clone(),
            backend: "declarative".to_string(),
            reason: reason.into(),
        }
    }

    /// Refuses a pack whose declarations and content disagree.
    fn validate(&mut self) -> Result<(), ExtHostError> {
        for (id, spec) in &self.file.ui {
            spec.validate()
                .map_err(|e| self.bad(format!("ui[{id}]: {e}")))?;
            self.expect_kind(id, CapabilityKind::UiPanel, "ui")?;
        }
        for (id, overlay) in &self.file.overlays {
            overlay
                .validate()
                .map_err(|e| self.bad(format!("overlays[{id}]: {e}")))?;
            self.expect_kind(id, CapabilityKind::ViewportOverlay, "overlays")?;
        }
        for (id, lut) in &self.file.color_maps {
            if lut.len() != 256 {
                return Err(self.bad(format!(
                    "color_maps[{id}] has {} entries: a colour map is exactly 256 RGBA rows so \
                     a scalar maps to a colour without the host guessing an interpolation",
                    lut.len()
                )));
            }
            self.expect_kind(id, CapabilityKind::AssetPack, "color_maps")?;
        }
        // Kernels: read the source (inline or file), then validate it. Taken
        // out and put back so `resident_bytes` can be charged while iterating.
        let kernels = std::mem::take(&mut self.file.kernels);
        for (id, record) in &kernels {
            let src = record
                .resolve_source(&self.dir)
                .map_err(|e| self.bad(format!("kernels[{id}]: {e}")))?;
            self.resident_bytes += src.len() as u64;
            validate_wgsl(&src, &record.entry_point)
                .map_err(|e| self.bad(format!("kernels[{id}] (`{}`): {e}", record.entry_point)))?;
            if record.workgroup.contains(&0) {
                return Err(self.bad(format!(
                    "kernels[{id}].workgroup is {:?}: a zero-sized dimension dispatches nothing",
                    record.workgroup
                )));
            }
            self.expect_kind(id, CapabilityKind::GpuKernel, "kernels")?;
        }
        self.file.kernels = kernels;
        // Data and fixed answers: every key must be declared, and every
        // declared capability that this backend is expected to answer must
        // have content.
        for id in self.file.data.keys() {
            if !self.kinds.contains_key(id) {
                return Err(self.bad(format!(
                    "data[{id}] is not declared in extension.json: add a capability with \
                     `\"id\": \"{id}\"`, or drop the entry"
                )));
            }
        }
        for id in self.file.capabilities.keys() {
            if !self.kinds.contains_key(id) {
                return Err(self.bad(format!(
                    "capabilities[{id}] is not declared in extension.json: add a capability \
                     with `\"id\": \"{id}\"`, or drop the entry"
                )));
            }
        }
        for (id, kind) in &self.kinds {
            let answered = match kind {
                CapabilityKind::UiPanel => self.file.ui.contains_key(id),
                CapabilityKind::ViewportOverlay => self.file.overlays.contains_key(id),
                CapabilityKind::GpuKernel => self.file.kernels.contains_key(id),
                CapabilityKind::AssetPack => {
                    self.file.color_maps.contains_key(id)
                        || self.file.data.contains_key(id)
                        || self.file.capabilities.contains_key(id)
                }
                CapabilityKind::DataConnector | CapabilityKind::McpTool => {
                    self.file.data.contains_key(id) || self.file.capabilities.contains_key(id)
                }
                _ => {
                    self.file.capabilities.contains_key(id) || self.file.data.contains_key(id)
                }
            };
            if !answered {
                return Err(self.bad(format!(
                    "capability `{id}` is declared as a `{}` but pack.json has no `{}` entry \
                     for it: a declarative backend cannot run code, so every declared \
                     capability needs content",
                    kind.as_str(),
                    match kind {
                        CapabilityKind::UiPanel => "ui",
                        CapabilityKind::ViewportOverlay => "overlays",
                        CapabilityKind::GpuKernel => "kernels",
                        CapabilityKind::AssetPack => "color_maps/data",
                        _ => "data/capabilities",
                    }
                )));
            }
        }
        Ok(())
    }

    fn expect_kind(
        &self,
        id: &str,
        want: CapabilityKind,
        section: &str,
    ) -> Result<(), ExtHostError> {
        match self.kinds.get(id) {
            Some(kind) if *kind == want => Ok(()),
            Some(kind) => Err(self.bad(format!(
                "{section}[{id}] is a `{}` capability, so its content does not belong under \
                 `{section}`: declare it with the matching kind in extension.json",
                kind.as_str()
            ))),
            None => Err(self.bad(format!(
                "{section}[{id}] is not declared in extension.json: add a capability with \
                 `\"kind\": \"{}\"`, `\"id\": \"{id}\"`",
                want.as_str()
            ))),
        }
    }

    /// The kernel a `gpu_kernel:` capability answers with.
    pub fn kernel(&self, id: &str) -> Option<&KernelRecord> {
        self.file.kernels.get(id)
    }

    /// The panel a `ui_panel:` capability answers with.
    pub fn ui(&self, id: &str) -> Option<&UiSpec> {
        self.file.ui.get(id)
    }

    /// Every kernel in the pack, for the manager's list.
    pub fn kernel_ids(&self) -> Vec<&str> {
        self.file.kernels.keys().map(String::as_str).collect()
    }
}

impl ExtensionBackend for DeclarativePack {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Declarative
    }

    fn invoke(
        &mut self,
        capability: &str,
        args_json: &[u8],
        ctx: &mut InvokeContext<'_>,
    ) -> Result<Vec<u8>, ExtHostError> {
        ctx.log(format!("declarative: answering `{capability}`"));
        let args: serde_json::Value =
            serde_json::from_slice(args_json).unwrap_or(serde_json::Value::Null);
        let kind = self.kinds.get(capability).copied();
        let answer: serde_json::Value = if let Some(kind) = kind {
            match kind {
                CapabilityKind::UiPanel => {
                    let spec = self.file.ui.get(capability).ok_or_else(|| {
                        self.bad(format!("ui[{capability}] is missing"))
                    })?;
                    serde_json::to_value(spec).map_err(|e| self.bad(e.to_string()))?
                }
                CapabilityKind::ViewportOverlay => {
                    let overlay = self.file.overlays.get(capability).ok_or_else(|| {
                        self.bad(format!("overlays[{capability}] is missing"))
                    })?;
                    serde_json::to_value(overlay).map_err(|e| self.bad(e.to_string()))?
                }
                CapabilityKind::GpuKernel => {
                    let kernel = self.file.kernels.get(capability).ok_or_else(|| {
                        self.bad(format!("kernels[{capability}] is missing"))
                    })?;
                    let mut answer =
                        serde_json::to_value(kernel).map_err(|e| self.bad(e.to_string()))?;
                    // The record is answered as its author wrote it, so the
                    // resolved source is added beside it: a caller holding
                    // `file` alone could not read it, because the path is
                    // relative to the extension directory and not to the
                    // caller's working directory.
                    let source = kernel
                        .resolve_source(&self.dir)
                        .map_err(|e| self.bad(format!("kernels[{capability}]: {e}")))?;
                    answer["wgsl"] = serde_json::Value::String(source);
                    answer
                }
                _ => {
                    if let Some(lut) = self.file.color_maps.get(capability) {
                        serde_json::to_value(lut).map_err(|e| self.bad(e.to_string()))?
                    } else if let Some(value) = self.file.capabilities.get(capability) {
                        substitute_args(value, &args)
                    } else if let Some(value) = self.file.data.get(capability) {
                        substitute_args(value, &args)
                    } else {
                        return Err(self.bad(format!(
                            "capability `{capability}` has no content in pack.json"
                        )));
                    }
                }
            }
        } else if let Some(value) = self.file.capabilities.get(capability) {
            substitute_args(value, &args)
        } else if let Some(value) = self.file.data.get(capability) {
            substitute_args(value, &args)
        } else if let Some(lut) = self.file.color_maps.get(capability) {
            serde_json::to_value(lut).map_err(|e| self.bad(e.to_string()))?
        } else {
            return Err(self.bad(format!(
                "`{capability}` is not one of this pack's capabilities (declared: {})",
                self.kinds.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        };
        serde_json::to_vec(&answer).map_err(|e| self.bad(format!("could not serialize: {e}")))
    }

    fn memory_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

/// Replaces every `"$args"` string with the call's arguments.
///
/// Recursive over objects and arrays; a `"$args"` anywhere else (a key, a
/// number) is left alone, because only the value position can hold it.
fn substitute_args(value: &serde_json::Value, args: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) if s == "$args" => args.clone(),
        serde_json::Value::Array(items) => serde_json::Value::Array(
            items
                .iter()
                .map(|v| substitute_args(v, args))
                .collect::<Vec<_>>(),
        ),
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), substitute_args(v, args)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// A pack's declared ABI has no way to say "this is code", so the kind list
/// is the only thing a caller can dispatch on.
impl DeclarativePack {
    /// The pack's own `description`, for the manager.
    pub fn description(&self) -> Option<&str> {
        self.file.description.as_deref()
    }

    /// Parses and validates `wgsl` with `naga`, naming the position of a
    /// refusal.
    ///
    /// Public so `builder` and the gate tests validate the same bytes the
    /// loader will, instead of a second, drifting copy of this check.
    pub fn validate_kernel(wgsl: &str, entry_point: &str) -> Result<(), String> {
        validate_wgsl(wgsl, entry_point)
    }
}

fn validate_wgsl(source: &str, entry_point: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| {
        let mut text = String::from("WGSL does not parse: ");
        text.push_str(&e.emit_to_string(source));
        text
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("WGSL does not validate: {:?}", e.as_inner()))?;
    let has_entry = module.entry_points.iter().any(|ep| ep.name == entry_point);
    if !has_entry {
        return Err(format!(
            "no entry point named `{entry_point}` (found: {})",
            if module.entry_points.is_empty() {
                "none".to_string()
            } else {
                module
                    .entry_points
                    .iter()
                    .map(|ep| ep.name.clone())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        ));
    }
    Ok(())
}

/// The manifest helper a scaffold and a hand-written pack both use to build
/// a declarative capability declaration.
pub fn declarative_capability(kind: CapabilityKind, id: &str) -> blackbird_ext_abi::CapabilityDecl {
    blackbird_ext_abi::CapabilityDecl {
        kind,
        id: id.to_string(),
        mode: blackbird_ext_abi::CapabilityMode::Add,
        target: None,
        priority: 0,
        entry: None,
        description: None,
        params_schema: None,
    }
}

/// A refusal this module raises before a backend exists — every path here
/// goes through [`ExtHostError::Backend`], which names the extension and the
/// backend, so an operator can tell a bad pack from a bad manifest.
#[cfg(test)]
mod tests {
    use super::*;

    const GOOD_KERNEL: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y;
    if (i > 1000000u) { return; }
}
"#;

    #[test]
    fn a_good_kernel_validates_and_a_broken_one_names_why() {
        validate_wgsl(GOOD_KERNEL, "main").expect("the kernel is valid");
        let err = validate_wgsl("fn oops( {", "main").unwrap_err();
        assert!(err.contains("does not parse"), "{err}");
        let err = validate_wgsl(GOOD_KERNEL, "not_the_entry").unwrap_err();
        assert!(err.contains("no entry point named `not_the_entry`"), "{err}");
        assert!(err.contains("found: main"), "{err}");
        // Parsec fine, stores into a read-only buffer: the error comes from
        // the validator, not the parser, which is the path a hand-written
        // kernel is most likely to hit.
        let err = validate_wgsl(
            "@group(0) @binding(0) var<storage, read> src: array<f32>;\n\
             @compute @workgroup_size(1) fn main() { src[0] = 1.0; }",
            "main",
        )
        .unwrap_err();
        assert!(err.contains("does not validate"), "{err}");
    }

    #[test]
    fn the_args_sentinel_is_substituted_at_any_depth() {
        let value = serde_json::json!({
            "echo": "$args",
            "nested": ["$args", 1],
            "kept": "literal"
        });
        let args = serde_json::json!({"alpha_deg": 4.0});
        let out = substitute_args(&value, &args);
        assert_eq!(out["echo"], args);
        assert_eq!(out["nested"][0], args);
        assert_eq!(out["nested"][1], serde_json::json!(1));
        assert_eq!(out["kept"], serde_json::json!("literal"));
    }

    fn manifest_with(ids: &[(&str, CapabilityKind)]) -> ExtensionManifest {
        ExtensionManifest {
            schema_version: blackbird_ext_abi::EXT_SCHEMA_VERSION.to_string(),
            abi_version: blackbird_ext_abi::EXT_ABI_VERSION,
            id: "user.pack".to_string(),
            name: "Pack".to_string(),
            version: "0.1.0".to_string(),
            description: None,
            backend: BackendKind::Declarative,
            entry: Some("pack.json".to_string()),
            capabilities: ids
                .iter()
                .map(|(id, kind)| declarative_capability(*kind, id))
                .collect(),
            memory_budget_mb: None,
            vram_budget_mb: None,
            files: Vec::new(),
            license: None,
            authors: Vec::new(),
        }
    }

    /// Gate: a pack that declares a capability it cannot answer is refused
    /// at load, so `ext load` succeeding means every address answers.
    #[test]
    fn a_declared_capability_with_no_content_is_refused_at_load() {
        let dir = std::env::temp_dir().join(format!("bb-pack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pack.json");
        std::fs::write(&path, r#"{"data": {"user.pack.table": {"k": 1}}}"#).unwrap();

        let manifest = manifest_with(&[
            ("user.pack.table", CapabilityKind::AssetPack),
            ("user.pack.missing", CapabilityKind::McpTool),
        ]);
        let err = DeclarativePack::load(&manifest, &path).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("user.pack.missing"), "{text}");
        assert!(text.contains("no `data/capabilities` entry"), "{text}");

        let manifest = manifest_with(&[("user.pack.table", CapabilityKind::AssetPack)]);
        let mut pack = DeclarativePack::load(&manifest, &path).unwrap();
        let mut ctx = InvokeContext {
            extension_id: "user.pack",
            capability: "user.pack.table",
            cancel: &blackbird_core::CancelToken::never(),
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let out = pack
            .invoke("user.pack.table", b"{}", &mut ctx)
            .expect("a declared asset answers");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&out).unwrap(),
            serde_json::json!({"k": 1})
        );
        let err = pack
            .invoke("user.pack.nope", b"{}", &mut ctx)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not one of this pack's capabilities"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }


    /// A kernel given as a `file` loads, and the refusal names the extension.
    ///
    /// Two defects lived here. `validate` read the file into `record.wgsl` and
    /// left `record.file` set, so the very next resolution step saw both
    /// fields populated and refused its own work as "states both `wgsl` and
    /// `file`" — which meant **every** `file`-only kernel was unloadable, while
    /// the inline form worked. And the refusal escaped as an `ExtHostError`
    /// built without the extension id, so the operator read ``for `` `` and had
    /// nothing to search for.
    #[test]
    fn a_kernel_read_from_a_file_loads_and_is_answered_with_its_source() {
        let dir = std::env::temp_dir().join(format!("bb-pack-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("kernel.wgsl"), GOOD_KERNEL).unwrap();
        let path = dir.join("pack.json");
        std::fs::write(
            &path,
            r#"{"kernels": {"user.pack.k": {"entry_point": "main", "file": "kernel.wgsl"}}}"#,
        )
        .unwrap();
        let manifest = manifest_with(&[("user.pack.k", CapabilityKind::GpuKernel)]);
        let mut pack = DeclarativePack::load(&manifest, &path)
            .expect("a kernel given as a file must load: this was the bug");
        // The record stays as its author wrote it, so `ext inspect` shows the
        // file rather than a copy of its text.
        let record = pack.kernel("user.pack.k").unwrap();
        assert_eq!(record.file.as_deref(), Some("kernel.wgsl"));
        assert!(
            record.wgsl.is_none(),
            "validate must not rewrite the record it is validating"
        );
        assert!(pack.memory_bytes() > 0, "the file's bytes are resident");

        // The answer carries the resolved source: a caller holding `file` alone
        // could not read it, because the path is relative to the extension
        // directory and not to the caller's working directory.
        let never = blackbird_core::CancelToken::never();
        let mut ctx = InvokeContext {
            extension_id: "user.pack",
            capability: "user.pack.k",
            cancel: &never,
            vram_limit_bytes: crate::DEFAULT_VRAM_BUDGET_BYTES,
            logs: Vec::new(),
        };
        let answer = pack.invoke("user.pack.k", b"{}", &mut ctx).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&answer).unwrap();
        assert_eq!(value["entry_point"], "main");
        assert_eq!(value["file"], "kernel.wgsl");
        assert!(
            value["wgsl"].as_str().unwrap().contains("global_invocation_id"),
            "the answer must carry the source it validated: {value}"
        );

        // A `file` that names another directory is refused by name, with the
        // extension id in the message.
        std::fs::write(
            &path,
            r#"{"kernels": {"user.pack.k": {"file": "../escape.wgsl"}}}"#,
        )
        .unwrap();
        let err = DeclarativePack::load(&manifest, &path).unwrap_err().to_string();
        assert!(err.contains("inside the extension directory"), "{err}");
        assert!(err.contains("user.pack"), "{err}");

        // A `file` that does not exist is refused naming the path attempted.
        std::fs::write(
            &path,
            r#"{"kernels": {"user.pack.k": {"file": "absent.wgsl"}}}"#,
        )
        .unwrap();
        let err = DeclarativePack::load(&manifest, &path).unwrap_err().to_string();
        assert!(err.contains("absent.wgsl"), "{err}");
        assert!(err.contains("user.pack"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_colour_map_that_is_not_256_rows_is_refused() {
        let dir = std::env::temp_dir().join(format!("bb-pack-cm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pack.json");
        std::fs::write(
            &path,
            r#"{"color_maps": {"user.pack.ramp": [[0,0,0,255],[255,255,255,255]]}}"#,
        )
        .unwrap();
        let manifest = manifest_with(&[("user.pack.ramp", CapabilityKind::AssetPack)]);
        let err = DeclarativePack::load(&manifest, &path).unwrap_err().to_string();
        assert!(err.contains("2 entries"), "{err}");
        assert!(err.contains("exactly 256"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_kernel_kind_mismatch_is_named() {
        let dir = std::env::temp_dir().join(format!("bb-pack-k-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pack.json");
        std::fs::write(
            &path,
            format!(
                r#"{{"kernels": {{"user.pack.k": {{"wgsl": {}}}}}}}"#,
                serde_json::to_string(GOOD_KERNEL).unwrap()
            ),
        )
        .unwrap();
        let manifest = manifest_with(&[("user.pack.k", CapabilityKind::AssetPack)]);
        let err = DeclarativePack::load(&manifest, &path).unwrap_err().to_string();
        assert!(err.contains("is a `asset_pack` capability"), "{err}");

        let manifest = manifest_with(&[("user.pack.k", CapabilityKind::GpuKernel)]);
        let pack = DeclarativePack::load(&manifest, &path).unwrap();
        assert_eq!(pack.kernel_ids(), vec!["user.pack.k"]);
        assert_eq!(pack.kernel("user.pack.k").unwrap().entry_point, "main");
        std::fs::remove_dir_all(&dir).ok();
    }
}
