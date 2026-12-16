//! The Extensions Manager window, the declarative `UiSpec` host, and the
//! viewport-overlay host.
//!
//! # What lives here, and what does not
//!
//! This module *drives* `blackbird-ext-host`; it holds no simulation logic.
//! Every number it shows comes from the registry's own `list()` / `slots()`
//! / `boot()` answer, and every action it offers is one of the registry's
//! public lifecycle calls (`load`, `unload`, `reload`, `enable`, `disable`)
//! or `build_extension`. The UI never guesses that an extension is loaded:
//! it asks the registry, which is the same answer the CLI and the MCP
//! server get.
//!
//! # Why a mod never touches `egui`
//!
//! A mod describes its panel as [`UiSpec`] data and its 3D contribution as
//! [`UiOverlayOutput`] arrays. This module renders both with host code. An
//! extension that could hand `egui` a widget would be compiled against one
//! `egui` version and linked into a host built against another, and the
//! failure mode is a corrupted frame rather than a refusal. The same
//! argument applies to `wgpu`: the overlay is validated
//! ([`UiOverlayOutput::validate`]) before a single vertex is uploaded.
//!
//! # The `MODDED` badge
//!
//! `registry.has_edits()` is true when any active layer is an `override` or
//! a `wrap`. A run whose numbers came from one of those is not the run the
//! core gates measured, so the badge is drawn from the same call the
//! receipt's `gate_note` is built from — there is no second notion of
//! "modded" that could disagree with the receipt.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex, MutexGuard};

use blackbird_ext_abi::{UiOverlayOutput, UiSpec, UiWidget};
use blackbird_ext_host::live_host::{loaded_live_steppers, LiveStepperChoice, SharedLiveHost};
use blackbird_ext_host::{
    BootProfile, BootReport, CapabilityKind, ExtensionRegistry, ExtensionState,
};
use eframe::egui;

use crate::mesh_field::DisplaySnapshot;

/// One loaded `ui_panel` capability, as the window renders it.
#[derive(Debug, Clone)]
pub struct ModPanel {
    /// The extension that owns the capability.
    pub ext_id: String,
    /// `ui_panel:<id>` — the address a button's action is resolved against.
    pub address: String,
    pub spec: UiSpec,
    /// Current widget values, keyed by widget id. Seeded from the spec and
    /// edited in place; an action sends this map so the mod sees what the
    /// user set without the host having to interpret any of it.
    pub values: serde_json::Map<String, serde_json::Value>,
    /// The extension's answer to the last action, or the refusal.
    pub last_answer: Option<String>,
}

/// One loaded `viewport_overlay` capability's last answer.
#[derive(Debug, Clone)]
pub struct ModOverlay {
    pub ext_id: String,
    pub address: String,
    pub output: UiOverlayOutput,
}

/// One loaded `asset_pack` capability that answered a 256-row RGBA colour map,
/// as the mesh-field palette selector offers it.
///
/// The selector labels a row `"<name> (mod <ext_id>)"` and builds the palette
/// with [`crate::mesh_field::ColorMap::from_mod_lut`], so the ramp the view
/// draws names where it came from. Unloading the mod removes it from this list
/// on the next refresh; a ramp already selected stays drawn (the `ColorMap`
/// owns its table), and selecting it again needs the mod loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModColorMap {
    pub ext_id: String,
    /// The `asset_pack:<id>` capability address.
    pub address: String,
    /// The capability's declaration id (the part after `asset_pack:`).
    pub name: String,
    /// Exactly 256 RGBA rows, as the pack answered them.
    pub rows: Vec<[u8; 4]>,
}

/// Reads a `ColorMap` LUT from an `asset_pack` answer: 256 rows of four 8-bit
/// RGBA channels. A non-LUT answer (a material table, reference data) is an
/// error here and the caller simply skips it — the pack may hold other asset
/// kinds besides colour maps.
pub fn parse_color_lut(answer: &[u8]) -> Result<Vec<[u8; 4]>, String> {
    let value: serde_json::Value =
        serde_json::from_slice(answer).map_err(|e| format!("the answer is not JSON: {e}"))?;
    let rows = value
        .as_array()
        .ok_or_else(|| "the answer is not an array of RGBA rows".to_string())?;
    if rows.len() != 256 {
        return Err(format!(
            "the colour map has {} rows: a colour map is exactly 256 RGBA rows",
            rows.len()
        ));
    }
    let mut out = Vec::with_capacity(256);
    for (i, row) in rows.iter().enumerate() {
        let arr = row
            .as_array()
            .ok_or_else(|| format!("row {i} is not an RGBA array"))?;
        if arr.len() != 4 {
            return Err(format!(
                "row {i} has {} entries: expected four RGBA channels",
                arr.len()
            ));
        }
        let mut rgba = [0_u8; 4];
        for (c, v) in arr.iter().enumerate() {
            let Some(n) = v.as_u64() else {
                return Err(format!(
                    "row {i} channel {c} is not a non-negative integer"
                ));
            };
            rgba[c] = u8::try_from(n).map_err(|_| {
                format!("row {i} channel {c} is {n}: an 8-bit channel is 0..=255")
            })?;
        }
        out.push(rgba);
    }
    Ok(out)
}

/// A build running on a worker thread.
struct BuildJob {
    dir: PathBuf,
    rx: Receiver<Result<String, String>>,
}

/// Everything the Extensions Manager window owns.
pub struct ExtensionsManager {
    /// `None` until the window is first opened: the registry is built
    /// lazily, so a run that never opens the manager never boots mods.
    ///
    /// Behind `Arc<Mutex<_>>` because a mod `live_stepper` runs on the live
    /// worker thread: the worker and this manager share the one registry, so
    /// an `unload` (or a `reload`) on the UI thread is seen by the very next
    /// step instead of by a stale copy of the slot stack.
    registry: Option<Arc<Mutex<ExtensionRegistry>>>,
    /// The boot report of the first boot (what loaded, what was refused).
    boot: Option<BootReport>,
    /// The project root the registry discovers under.
    project_root: PathBuf,
    /// Human-readable history: every lifecycle call, and why it failed.
    log: Vec<String>,
    /// The extension whose row is expanded in the detail pane.
    selected: Option<String>,
    /// Text filter over the extension list.
    filter: String,
    /// Loaded panels, refreshed on demand and after every lifecycle change.
    panels: Vec<ModPanel>,
    /// Loaded overlays, refreshed with the panels.
    overlays: Vec<ModOverlay>,
    /// Loaded mod colour maps (256-row RGBA LUTs), refreshed with the panels
    /// so the mesh-field palette selector can offer them.
    color_maps: Vec<ModColorMap>,
    /// Why the last panel/overlay refresh produced nothing, when it failed.
    refresh_error: Option<String>,
    /// Bumped by every `refresh()`.
    ///
    /// `overlay_key` includes it because a reload can answer the same array
    /// lengths with different coordinates: a key built from lengths alone
    /// would leave the old geometry on screen after a reload.
    revision: u64,
    /// A build is running; the frame loop must not block on it.
    build: Option<BuildJob>,
    /// One-line status under the buttons.
    status: String,
    /// The tab the window is showing.
    tab: ManagerTab,
    /// Loaded mod `live_stepper` capabilities, refreshed with the panels and
    /// overlays so a frame does not lock the registry while the live worker
    /// is inside a mod call.
    live_steppers: Vec<LiveStepperChoice>,
    /// Optional first-show window position (used by the phase-3 probe to
    /// tile windows; interactive use keeps egui's default placement).
    pub window_pos: Option<[f32; 2]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManagerTab {
    Extensions,
    Panels,
    Overlay,
}

impl ExtensionsManager {
    /// A manager for `project_root` that has not booted anything yet.
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            registry: None,
            boot: None,
            project_root: project_root.into(),
            log: Vec::new(),
            selected: None,
            filter: String::new(),
            panels: Vec::new(),
            overlays: Vec::new(),
            color_maps: Vec::new(),
            refresh_error: None,
            revision: 0,
            build: None,
            status: String::new(),
            tab: ManagerTab::Extensions,
            live_steppers: Vec::new(),
            window_pos: None,
        }
    }

    /// Boots the standard profile once.
    ///
    /// Called when the window first opens. A refused extension is recorded
    /// in `boot.refused` and the boot continues: one bad mod must not make
    /// the manager window unusable, which is the same rule the CLI and the
    /// MCP server follow.
    pub fn ensure_booted(&mut self) {
        if self.registry.is_some() {
            return;
        }
        let mut registry = ExtensionRegistry::new(&self.project_root);
        registry.set_profile(BootProfile::Standard);
        match registry.boot() {
            Ok(report) => {
                self.log.push(format!(
                    "booted `{}`: discovered {}, loaded {}, refused {}, rejected {}",
                    report.profile,
                    report.discovered,
                    report.loaded.len(),
                    report.refused.len(),
                    report.rejected_manifests.len()
                ));
                for f in &report.refused {
                    self.log.push(format!("refused {}: {}", f.id, f.reason));
                }
                for f in &report.rejected_manifests {
                    self.log
                        .push(format!("rejected manifest {}: {}", f.id, f.reason));
                }
                self.boot = Some(report);
            }
            Err(e) => {
                // A refused *boot* is not a dead window: the registry still
                // discovers, so `ext list`-equivalent rows are shown with the
                // reason instead of an empty manager.
                self.log.push(format!("boot failed: {e}"));
            }
        }
        self.registry = Some(Arc::new(Mutex::new(registry)));
        self.refresh();
    }

    /// Loads `id`, logging the outcome and refreshing panels and overlays.
    ///
    /// The same call the row's Load button makes, exposed so the
    /// `--extensions-probe` harness drives the real manager instead of a
    /// parallel path that could drift from what a click does.
    pub fn load(&mut self, id: &str) {
        self.lifecycle("load", id);
    }

    /// Unloads `id`, logging the outcome and refreshing panels and overlays.
    pub fn unload(&mut self, id: &str) {
        self.lifecycle("unload", id);
    }

    /// Reloads `id`, logging the outcome and refreshing panels and overlays.
    pub fn reload(&mut self, id: &str) {
        self.lifecycle("reload", id);
    }

    /// True when an active layer is an `override` or a `wrap`.
    ///
    /// This is the same question `RunReceipt.gate_note` is built from, so the
    /// badge and the receipt cannot disagree.
    pub fn modded(&self) -> bool {
        self.registry
            .as_ref()
            .map(|r| r.lock().map(|r| r.has_edits()).unwrap_or(false))
            .unwrap_or(false)
    }

    /// Loaded extension count, for the badge's tooltip.
    pub fn loaded_count(&self) -> usize {
        self.registry
            .as_ref()
            .map(|r| r.lock().map(|r| r.loaded_count()).unwrap_or(0))
            .unwrap_or(0)
    }

    /// A handle the live worker thread can call `live_stepper` capabilities
    /// through. It shares this manager's registry, so `unload`/`reload` take
    /// effect on the next step.
    pub fn live_host(&mut self) -> SharedLiveHost {
        if self.registry.is_none() {
            self.ensure_booted();
        }
        let registry = self
            .registry
            .as_ref()
            .expect("ensure_booted installs a registry")
            .clone();
        SharedLiveHost::new(registry)
    }

    /// Loaded mod `live_stepper` capabilities the live-mode picker offers.
    /// Refreshed on boot and after every lifecycle call.
    pub fn live_steppers(&self) -> &[LiveStepperChoice] {
        &self.live_steppers
    }

    /// True once the manager has booted (or failed to boot) its registry.
    pub fn is_booted(&self) -> bool {
        self.registry.is_some()
    }

    /// The address a loaded extension answers `builtin_id`'s slot at, or
    /// `None` when the first-party stepper is the one that runs. Does not
    /// boot: before the manager is booted, no mod answers anything.
    pub fn edited_live_stepper(&self, builtin_id: &str) -> Option<String> {
        let registry = self.registry.as_ref()?.lock().ok()?;
        blackbird_ext_host::live_host::edited_live_stepper(&registry, builtin_id)
    }

    /// The 3D overlays the viewport should composite, if any.
    pub fn overlays(&self) -> &[ModOverlay] {
        &self.overlays
    }

    /// Loaded mod colour maps (256-row RGBA LUTs) the palette selector offers.
    /// Refreshed on boot and after every lifecycle call.
    pub fn color_maps(&self) -> &[ModColorMap] {
        &self.color_maps
    }

    /// Whether the manager holds anything worth drawing in the viewport.
    pub fn has_overlays(&self) -> bool {
        !self.overlays.is_empty()
    }

    /// A cheap key for the current overlay set.
    ///
    /// The viewport recomposes only when this changes: comparing the arrays
    /// themselves would be a per-frame deep compare of every vertex, and
    /// recomposing every frame would rebuild the snapshot for a set that has
    /// not moved.
    pub fn overlay_key(&self) -> Option<u64> {
        if self.overlays.is_empty() {
            return None;
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            hash ^= v;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        // Every refresh re-reads the answers. Two refreshes with identical
        // lengths can still hold different coordinates (a reloaded mod that
        // moved its triangle), so the revision is part of the key.
        mix(self.revision);
        for overlay in &self.overlays {
            for byte in overlay.address.as_bytes() {
                mix(*byte as u64);
            }
            mix(overlay.output.positions.len() as u64);
            mix(overlay.output.triangles.len() as u64);
            mix(overlay.output.ribbons.len() as u64);
            mix(overlay.output.scalars.len() as u64);
        }
        Some(hash)
    }

    fn registry_mut(&mut self) -> MutexGuard<'_, ExtensionRegistry> {
        if self.registry.is_none() {
            self.ensure_booted();
        }
        self.registry
            .as_ref()
            .expect("ensure_booted installs a registry")
            .lock()
            .expect("the extension registry lock is held for one call at a time")
    }

    /// Re-reads the loaded `ui_panel` and `viewport_overlay` capabilities.
    ///
    /// A capability that answers something the ABI cannot read is recorded
    /// as an error and skipped — never rendered as an empty panel, because an
    /// empty panel looks like a mod that has nothing to say.
    pub fn refresh(&mut self) {
        let Some(registry) = self.registry.as_ref() else {
            return;
        };
        let mut registry = registry
            .lock()
            .expect("the extension registry lock is held for one call at a time");
        self.revision = self.revision.wrapping_add(1);
        let addresses: Vec<(CapabilityKind, String, String)> = registry
            .slots()
            .filter(|slot| {
                matches!(
                    slot.kind,
                    CapabilityKind::UiPanel
                        | CapabilityKind::ViewportOverlay
                        | CapabilityKind::AssetPack
                ) && slot.active().is_some()
            })
            .map(|slot| {
                (
                    slot.kind,
                    slot.address.clone(),
                    slot.active()
                        .map(|l| l.ext_id.clone())
                        .unwrap_or_default(),
                )
            })
            .collect();
        let mut panels = Vec::new();
        let mut overlays = Vec::new();
        let mut color_maps = Vec::new();
        let mut errors = Vec::new();
        for (kind, address, ext_id) in addresses {
            let answer = match registry.invoke(
                &address,
                b"{}",
                &blackbird_core::CancelToken::never(),
            ) {
                Ok(bytes) => bytes,
                Err(e) => {
                    errors.push(format!("{address}: {e}"));
                    continue;
                }
            };
            match kind {
                CapabilityKind::UiPanel => match parse_panel(&answer) {
                    Ok(spec) => {
                        let values = seed_values(&spec);
                        // Keep what the user already set for a panel that
                        // was refreshed by a lifecycle change: a load/unload
                        // of an unrelated mod must not reset a slider.
                        if let Some(previous) = self
                            .panels
                            .iter()
                            .find(|p| p.address == address)
                            .map(|p| (p.values.clone(), p.last_answer.clone()))
                        {
                            panels.push(ModPanel {
                                ext_id,
                                address,
                                spec,
                                values: previous.0,
                                last_answer: previous.1,
                            });
                        } else {
                            panels.push(ModPanel {
                                ext_id,
                                address,
                                spec,
                                values,
                                last_answer: None,
                            });
                        }
                    }
                    Err(e) => errors.push(format!("{address}: {e}")),
                },
                CapabilityKind::ViewportOverlay => match parse_overlay(&answer) {
                    Ok(output) => overlays.push(ModOverlay {
                        ext_id,
                        address,
                        output,
                    }),
                    Err(e) => errors.push(format!("{address}: {e}")),
                },
                CapabilityKind::AssetPack => {
                    // An `asset_pack` can be a colour map, a material table or
                    // reference data. Only a 256-row RGBA LUT is a palette
                    // candidate; any other valid asset answer is skipped
                    // quietly rather than reported as a refresh failure.
                    if let Ok(rows) = parse_color_lut(&answer) {
                        let name = address
                            .strip_prefix("asset_pack:")
                            .unwrap_or(&address)
                            .to_string();
                        color_maps.push(ModColorMap {
                            ext_id,
                            address,
                            name,
                            rows,
                        });
                    }
                }
                _ => {}
            }
        }
        self.live_steppers = loaded_live_steppers(&registry);
        drop(registry);
        self.panels = panels;
        self.overlays = overlays;
        self.color_maps = color_maps;
        self.refresh_error = if errors.is_empty() {
            None
        } else {
            Some(errors.join("\n"))
        };
    }

    /// Runs one lifecycle call, logs its outcome, then refreshes the panels.
    fn lifecycle(&mut self, verb: &str, id: &str) {
        if !matches!(verb, "load" | "unload" | "reload" | "enable" | "disable") {
            self.log
                .push(format!("internal: unknown lifecycle verb `{verb}`"));
            return;
        }
        let result = {
            let mut registry = self.registry_mut();
            match verb {
                "load" => registry.load(id),
                "unload" => registry.unload(id),
                "reload" => registry.reload(id),
                "enable" => registry.enable(id),
                _ => registry.disable(id),
            }
        };
        match result {
            Ok(()) => {
                self.status = format!("{verb} {id}: ok");
                self.log.push(format!("{verb} {id}: ok"));
            }
            Err(e) => {
                self.status = format!("{verb} {id}: {e}");
                self.log.push(format!("{verb} {id}: {e}"));
            }
        }
        self.refresh();
    }

    /// Starts `build_extension` on a worker thread.
    ///
    /// A build runs `cargo`, which takes seconds even for a cache hit and
    /// minutes for a fresh mod. Doing it on the frame thread would freeze the
    /// window, so the result arrives through a channel and `poll_build`
    /// picks it up.
    fn start_build(&mut self, dir: PathBuf) {
        if self.build.is_some() {
            self.status = "a build is already running".to_string();
            return;
        }
        let (tx, rx) = channel();
        let opts = blackbird_ext_host::BuildOptions::default();
        let thread_dir = dir.clone();
        std::thread::Builder::new()
            .name("bb-ext-build".to_string())
            .spawn(move || {
                let result = blackbird_ext_host::build_extension(&thread_dir, &opts)
                    .map(|report| {
                        format!(
                            "built {} ({} bytes, {} pins{})",
                            report.id,
                            report.artefact_bytes,
                            report.pins.len(),
                            if report.manifest_rewritten {
                                ", manifest rewritten"
                            } else {
                                ""
                            }
                        )
                    })
                    .map_err(|e| e.to_string());
                // The receiver may be gone if the window closed; that is not
                // an error, the build already happened on disk.
                let _ = tx.send(result);
            })
            .expect("spawning the extension build thread");
        self.status = format!("building {}", dir.display());
        self.log.push(format!("build {}", dir.display()));
        self.build = Some(BuildJob { dir, rx });
    }

    /// Collects a finished build, reloading the extension when it succeeded.
    fn poll_build(&mut self) {
        let Some(job) = &self.build else {
            return;
        };
        match job.rx.try_recv() {
            Ok(Ok(message)) => {
                let dir = job.dir.clone();
                self.build = None;
                self.status = message.clone();
                self.log.push(message);
                // Reload by id when discovery knows the directory: a rebuild
                // that rewrote pins must be re-read from disk, and `reload`
                // is exactly that.
                let id = self.registry.as_ref().and_then(|r| {
                    let registry = r.lock().ok()?;
                    registry
                        .list(&[])
                        .into_iter()
                        .find(|s| Path::new(&s.dir) == dir)
                        .map(|s| s.id)
                });
                match id {
                    Some(id) => self.lifecycle("reload", &id),
                    None => {
                        self.log.push(format!(
                            "{}: built, but discovery does not know this directory yet; \
                             reopen the manager to discover it",
                            dir.display()
                        ))
                    }
                }
            }
            Ok(Err(message)) => {
                self.build = None;
                self.status = message.clone();
                self.log.push(format!("build failed: {message}"));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.build = None;
                self.status = "the build thread stopped without an answer".to_string();
                self.log
                    .push("build failed: the build thread stopped without an answer".to_string());
            }
        }
    }

    /// Draws the window. `open` is the menu's toggle.
    pub fn show(&mut self, ctx: &egui::Context, open: &mut bool) {
        self.poll_build();
        let running_build = self.build.is_some();
        let mut win = egui::Window::new("Extensions")
            .open(open)
            .default_width(880.0)
            .default_height(620.0)
            .resizable(true);
        if let Some(pos) = self.window_pos {
            win = win.default_pos(pos);
        }
        win.show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.tab, ManagerTab::Extensions, "Extensions");
                    ui.selectable_value(
                        &mut self.tab,
                        ManagerTab::Panels,
                        format!("Mod Panels ({})", self.panels.len()),
                    );
                    ui.selectable_value(
                        &mut self.tab,
                        ManagerTab::Overlay,
                        format!("3D Overlay ({})", self.overlays.len()),
                    );
                    if self.modded() {
                        ui.colored_label(egui::Color32::from_rgb(255, 176, 32), "MODDED");
                    }
                });
                ui.separator();
                match self.tab {
                    ManagerTab::Extensions => self.show_extensions(ui, running_build),
                    ManagerTab::Panels => self.show_panels(ctx, ui),
                    ManagerTab::Overlay => self.show_overlays(ui),
                }
            });
    }

    fn show_extensions(&mut self, ui: &mut egui::Ui, running_build: bool) {
        // Everything the list needs is collected in one owned snapshot and the
        // registry borrow is dropped before any widget is drawn. Drawing inside
        // a live `&self.registry` borrow would forbid the `Rescan` button's
        // `discover()`, and a `&mut self` call inside an `egui` closure that
        // also reads `self` is the same conflict one layer down.
        let Some((profile, loaded, has_edits, roots, slots, rows, rejected)) = (|| {
            let registry = self.registry.as_ref()?.lock().ok()?;
            Some((
                registry.profile().as_str().to_string(),
                registry.loaded_count(),
                registry.has_edits(),
                registry
                    .roots()
                    .iter()
                    .map(|r| format!("{}: {}", r.label, r.path.display()))
                    .collect::<Vec<String>>(),
                registry
                    .slots()
                    .map(|s| {
                        (
                            s.kind.as_str().to_string(),
                            s.address.clone(),
                            s.layers.len(),
                            s.is_edited(),
                        )
                    })
                    .collect::<Vec<(String, String, usize, bool)>>(),
                registry.list(&[]),
                registry
                    .rejected()
                    .iter()
                    .map(|(path, reason)| (path.display().to_string(), reason.clone()))
                    .collect::<Vec<(String, String)>>(),
            ))
        })() else {
            ui.label("The registry has not booted yet.");
            return;
        };

        let mut rescan = false;
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "Profile {profile} | loaded {loaded} | edits {}",
                if has_edits { "yes" } else { "none" }
            ));
            if ui.button("Rescan").clicked() {
                rescan = true;
            }
        });
        ui.label(roots.join("   "));
        ui.horizontal(|ui| {
            ui.label("Filter:");
            ui.text_edit_singleline(&mut self.filter);
        });
        ui.separator();
        if rescan {
            self.registry_mut().discover();
            self.refresh();
        }

        // Core first, then every discovered extension. The core rows are the
        // first-party capability slots the registry registered at construction,
        // so the manager shows what a mod can wrap without a second list.
        let filter = self.filter.trim().to_ascii_lowercase();

        let mut action: Option<(&'static str, String)> = None;
        let mut build_dir: Option<PathBuf> = None;

        egui::ScrollArea::vertical()
            .id_salt("ext_manager_rows")
            // Explicit salt: `show_extensions` puts the log scroll area on the
            // same parent `Ui`, and two default scroll areas share one
            // `scope_id.with("scroll_area")` id (egui reports a clash).
            .max_height(340.0)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("ext_rows")
                    .num_columns(6)
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Extension");
                        ui.strong("Backend");
                        ui.strong("State");
                        ui.strong("RAM / VRAM");
                        ui.strong("Capabilities");
                        ui.strong("Actions");
                        ui.end_row();
                        for row in &rows {
                            if !filter.is_empty()
                                && !row.id.to_ascii_lowercase().contains(&filter)
                                && !row.name.to_ascii_lowercase().contains(&filter)
                            {
                                continue;
                            }
                            let label = if row.name.is_empty() {
                                row.id.clone()
                            } else {
                                format!("{}  ({})", row.id, row.name)
                            };
                            if ui.selectable_label(self.selected.as_deref() == Some(&row.id), label).clicked() {
                                self.selected = Some(row.id.clone());
                            }
                            ui.label(row.backend.as_str());
                            let state = match row.state {
                                ExtensionState::Loaded => "loaded",
                                ExtensionState::Discovered => "discovered",
                                ExtensionState::Disabled => "disabled",
                            };
                            ui.label(state);
                            ui.label(format!(
                                "{} / {}",
                                human_bytes(row.memory_bytes),
                                human_bytes(row.vram_bytes)
                            ));
                            ui.label(row.capabilities.len().to_string());
                            ui.horizontal(|ui| {
                                match row.state {
                                    ExtensionState::Loaded => {
                                        if ui.button("Unload").clicked() {
                                            action = Some(("unload", row.id.clone()));
                                        }
                                        if ui.button("Reload").clicked() {
                                            action = Some(("reload", row.id.clone()));
                                        }
                                        if ui.button("Disable").clicked() {
                                            action = Some(("disable", row.id.clone()));
                                        }
                                    }
                                    ExtensionState::Discovered => {
                                        if ui.button("Load").clicked() {
                                            action = Some(("load", row.id.clone()));
                                        }
                                        if ui.button("Disable").clicked() {
                                            action = Some(("disable", row.id.clone()));
                                        }
                                    }
                                    ExtensionState::Disabled => {
                                        if ui.button("Enable").clicked() {
                                            action = Some(("enable", row.id.clone()));
                                        }
                                    }
                                }
                                if ui
                                    .add_enabled(
                                        !running_build,
                                        egui::Button::new("Build & Reload"),
                                    )
                                    .clicked()
                                {
                                    build_dir = Some(PathBuf::from(&row.dir));
                                }
                            });
                            ui.end_row();
                        }
                    });
                if rows.is_empty() {
                    ui.label(format!(
                        "No extensions discovered under {}",
                        self.project_root.join("extensions").display()
                    ));
                }

                ui.separator();
                ui.collapsing(
                    format!("Core capability slots ({})", slots.len()),
                    |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("ext_manager_slots")
                            .max_height(180.0)
                            .show(ui, |ui| {
                                for (kind, address, layers, edited) in &slots {
                                    let mark = if *edited { " [edited]" } else { "" };
                                    ui.label(format!(
                                        "{kind:<15} {address}  ({layers} layer(s)){mark}"
                                    ));
                                }
                            });
                    },
                );
            });

        if let Some((verb, id)) = action {
            self.lifecycle(verb, &id);
        }
        if let Some(dir) = build_dir {
            self.start_build(dir);
        }

        if let Some(sel) = self.selected.clone() {
            ui.separator();
            ui.label(sel.as_str());
            let inspected = self.registry.as_ref().map(|r| {
                r.lock()
                    .expect("the extension registry lock is held for one call at a time")
                    .inspect(&sel)
            });
            match inspected {
                Some(Ok(detail)) => {
                    ui.label(format!(
                        "manifest sha256 {}  ({} pin(s))",
                        &detail.manifest_sha256[..detail.manifest_sha256.len().min(16)],
                        detail.manifest.files.len()
                    ));
                    if !detail.slots.is_empty() {
                        egui::Grid::new("ext_detail_slots")
                            .num_columns(3)
                            .striped(true)
                            .show(ui, |ui| {
                                ui.strong("Address");
                                ui.strong("Active layer");
                                ui.strong("Stack");
                                ui.end_row();
                                for slot in &detail.slots {
                                    ui.label(&slot.address);
                                    ui.label(
                                        slot.active()
                                            .map(|l| {
                                                format!("{} ({})", l.ext_id, l.mode.as_str())
                                            })
                                            .unwrap_or_else(|| "(base only)".to_string()),
                                    );
                                    ui.label(
                                        slot.layers
                                            .iter()
                                            .map(|l| {
                                                format!(
                                                    "{}:{} p{}",
                                                    l.ext_id,
                                                    l.mode.as_str(),
                                                    l.priority
                                                )
                                            })
                                            .collect::<Vec<_>>()
                                            .join(" > "),
                                    );
                                    ui.end_row();
                                }
                            });
                    }
                }
                Some(Err(e)) => {
                    ui.label(format!("inspect failed: {e}"));
                }
                None => {}
            }
        }

        // Refusals are shown with their named errors, not just logged: a
        // manifest refused at discovery (a sealed-invariant override, a
        // path-traversal entry, an invalid id) never becomes a row, so the
        // list above cannot say why it is missing.
        let mut refusals: Vec<(String, String)> = rejected;
        if let Some(boot) = &self.boot {
            for f in boot.refused.iter().chain(boot.rejected_manifests.iter()) {
                if !refusals
                    .iter()
                    .any(|(_, reason)| reason == &f.reason)
                {
                    refusals.push((f.id.clone(), f.reason.clone()));
                }
            }
        }
        if !refusals.is_empty() {
            ui.separator();
            ui.colored_label(
                egui::Color32::from_rgb(255, 176, 32),
                format!("Refused / sealed-invariant ({})", refusals.len()),
            );
            egui::ScrollArea::vertical()
                .id_salt("ext_manager_refusals")
                .max_height(90.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for (id, reason) in &refusals {
                        ui.label(format!("{id}: {reason}"));
                    }
                });
        }

        ui.separator();
        ui.horizontal(|ui| {
            if let Some(boot) = &self.boot {
                ui.label(format!(
                    "boot: loaded {} of {} discovered",
                    boot.loaded.len(),
                    boot.discovered
                ));
            }
            if let Some(error) = &self.refresh_error {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
            }
        });
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        egui::ScrollArea::vertical()
            .id_salt("ext_manager_log")
            .max_height(90.0)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &self.log {
                    ui.label(line);
                }
            });
    }

    fn show_panels(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        if self.panels.is_empty() {
            ui.label(
                "No loaded extension declares a `ui_panel` capability. A panel is a `UiSpec` \
                 JSON document; the host renders it, so a mod never links `egui`.",
            );
            if ui.button("Refresh panels").clicked() {
                self.refresh();
            }
            return;
        }
        let mut refresh = false;
        let mut invoke: Option<(String, String, serde_json::Value)> = None;
        for panel in self.panels.iter_mut() {
            ui.group(|ui| {
                ui.heading(&panel.spec.title);
                ui.label(format!("{}  ({})", panel.address, panel.ext_id));
                for widget in &panel.spec.widgets {
                    match widget {
                        UiWidget::Label { text } => {
                            ui.label(text);
                        }
                        UiWidget::MonospaceReport { text } => {
                            ui.add(
                                egui::TextEdit::multiline(&mut text.as_str())
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY),
                            );
                        }
                        UiWidget::SliderF64 {
                            id,
                            label,
                            min,
                            max,
                            step,
                            value,
                        } => {
                            let mut v = value_of(&panel.values, id).unwrap_or(*value);
                            let speed = step.unwrap_or((*max - *min) / 200.0);
                            ui.horizontal(|ui| {
                                ui.label(label);
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut v)
                                            .speed(speed)
                                            .range(*min..=*max),
                                    )
                                    .changed()
                                {
                                    panel.values.insert(id.clone(), serde_json::json!(v));
                                }
                            });
                        }
                        UiWidget::IntDrag {
                            id,
                            label,
                            min,
                            max,
                            value,
                        } => {
                            let mut v = value_of(&panel.values, id).unwrap_or(*value as f64);
                            ui.horizontal(|ui| {
                                ui.label(label);
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut v)
                                            .speed(1.0)
                                            .range(*min as f64..=*max as f64),
                                    )
                                    .changed()
                                {
                                    panel.values.insert(id.clone(), serde_json::json!(v as i64));
                                }
                            });
                        }
                        UiWidget::Checkbox { id, label, value } => {
                            let mut v = value_of(&panel.values, id)
                                .map(|x| x != 0.0)
                                .unwrap_or(*value);
                            if ui.checkbox(&mut v, label).changed() {
                                panel.values.insert(id.clone(), serde_json::json!(v));
                            }
                        }
                        UiWidget::Select {
                            id,
                            label,
                            options,
                            selected,
                        } => {
                            let mut current = options.get(*selected).cloned().unwrap_or_default();
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_label(label)
                                    .selected_text(current.clone())
                                    .show_ui(ui, |ui| {
                                        for option in options {
                                            if ui
                                                .selectable_label(current == *option, option)
                                                .clicked()
                                            {
                                                current = option.clone();
                                                panel.values.insert(
                                                    id.clone(),
                                                    serde_json::json!(current),
                                                );
                                            }
                                        }
                                    });
                            });
                        }
                        UiWidget::Button { id, label } => {
                            if ui.button(label).clicked() {
                                // A bare button is answered by the panel's own
                                // capability: the address is filled in by the
                                // action with the same id, when one exists.
                                if let Some(action) = panel
                                    .spec
                                    .actions
                                    .iter()
                                    .find(|a| a.id == *id)
                                {
                                    invoke = Some((
                                        panel.address.clone(),
                                        action.capability.clone(),
                                        merge_args(&action.args, &panel.values),
                                    ));
                                } else {
                                    panel.last_answer = Some(format!(
                                        "button `{id}` has no matching action; declare a \
                                         `UiAction` with the same id"
                                    ));
                                }
                            }
                        }
                        UiWidget::PlotXY {
                            id,
                            label,
                            points,
                        } => {
                            let axis = scalar_range_of(points);
                            ui.label(format!("{label}  ({} point(s), id `{id}`)", points.len()));
                            plot_points(ui, points, axis, id);
                        }
                        UiWidget::Table {
                            id,
                            label,
                            columns,
                            rows,
                        } => {
                            ui.label(label);
                            egui::ScrollArea::horizontal().id_salt(id).show(ui, |ui| {
                                egui::Grid::new(format!("{}-{}", panel.address, id))
                                    .num_columns(columns.len().max(1))
                                    .striped(true)
                                    .show(ui, |ui| {
                                        for c in columns {
                                            ui.strong(c);
                                        }
                                        ui.end_row();
                                        for row in rows {
                                            for cell in row {
                                                ui.label(cell);
                                            }
                                            ui.end_row();
                                        }
                                    });
                            });
                        }
                    }
                }
                for action in &panel.spec.actions {
                    let button = egui::Button::new(format!("{} ({})", action.label, action.id));
                    if ui.add(button).clicked() {
                        invoke = Some((
                            panel.address.clone(),
                            action.capability.clone(),
                            merge_args(&action.args, &panel.values),
                        ));
                    }
                }
                if let Some(answer) = &panel.last_answer {
                    ui.label(egui::RichText::new(answer).monospace());
                }
            });
        }
        if ui.button("Refresh panels").clicked() {
            refresh = true;
        }
        if let Some((panel_address, capability, args)) = invoke {
            self.invoke_panel_action(ctx, &panel_address, &capability, args);
        }
        if refresh {
            self.refresh();
        }
    }

    fn invoke_panel_action(
        &mut self,
        ctx: &egui::Context,
        panel_address: &str,
        capability: &str,
        args: serde_json::Value,
    ) {
        let text = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
        let answer = self.registry_mut().invoke(
            capability,
            text.as_bytes(),
            &blackbird_core::CancelToken::never(),
        );
        let line = match answer {
            Ok(bytes) => {
                let shown = match serde_json::from_slice::<serde_json::Value>(&bytes) {
                    Ok(value) => serde_json::to_string(&value)
                        .unwrap_or_else(|_| "<unprintable>".to_string()),
                    Err(_) => format!("{} raw byte(s), not JSON", bytes.len()),
                };
                format!("{capability} -> {shown}")
            }
            Err(e) => format!("{capability} refused: {e}"),
        };
        if let Some(panel) = self
            .panels
            .iter_mut()
            .find(|p| p.address == panel_address)
        {
            panel.last_answer = Some(line.clone());
        }
        self.log.push(line);
        ctx.request_repaint();
    }

    fn show_overlays(&mut self, ui: &mut egui::Ui) {
        if self.overlays.is_empty() {
            ui.label(
                "No loaded extension declares a `viewport_overlay` capability. An overlay is \
                 positions / triangles / scalars / ribbons / a 256-entry colour LUT, validated \
                 before the viewport uploads any of it.",
            );
            if ui.button("Refresh overlays").clicked() {
                self.refresh();
            }
            return;
        }
        for overlay in &self.overlays {
            ui.group(|ui| {
                ui.label(format!("{}  ({})", overlay.address, overlay.ext_id));
                let out = &overlay.output;
                ui.label(format!(
                    "{} vertices, {} triangles, {} scalars, {} ribbon(s), {} LUT entries",
                    out.positions.len(),
                    out.triangles.len(),
                    out.scalars.len(),
                    out.ribbons.len(),
                    out.colormap_lut.len()
                ));
                if let Some(report) = &out.report {
                    ui.label(egui::RichText::new(report).monospace());
                }
            });
        }
        if ui.button("Refresh overlays").clicked() {
            self.refresh();
        }
    }
}

/// Formats a byte count the way the row shows it.
fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if bytes == 0 {
        "0 B".to_string()
    } else if b < KIB {
        format!("{bytes} B")
    } else if b < KIB * KIB {
        format!("{:.1} KiB", b / KIB)
    } else if b < KIB * KIB * KIB {
        format!("{:.1} MiB", b / (KIB * KIB))
    } else {
        format!("{:.2} GiB", b / (KIB * KIB * KIB))
    }
}

/// Seeds the value map from a panel's own defaults.
fn seed_values(spec: &UiSpec) -> serde_json::Map<String, serde_json::Value> {
    let mut values = serde_json::Map::new();
    for widget in &spec.widgets {
        match widget {
            UiWidget::SliderF64 { id, value, .. } => {
                values.insert(id.clone(), serde_json::json!(value));
            }
            UiWidget::IntDrag { id, value, .. } => {
                values.insert(id.clone(), serde_json::json!(value));
            }
            UiWidget::Checkbox { id, value, .. } => {
                values.insert(id.clone(), serde_json::json!(value));
            }
            UiWidget::Select {
                id,
                options,
                selected,
                ..
            } => {
                if let Some(option) = options.get(*selected) {
                    values.insert(id.clone(), serde_json::json!(option));
                }
            }
            _ => {}
        }
    }
    values
}

/// A numeric widget value, or `None` when the user has not set one.
fn value_of(values: &serde_json::Map<String, serde_json::Value>, id: &str) -> Option<f64> {
    values.get(id).and_then(|v| v.as_f64())
}

/// The action's own arguments, plus the panel's current widget values under
/// `values`.
///
/// The two are kept apart on purpose: `args` is what the manifest said, and
/// `values` is what the user set. Merging them into one object would let a
/// widget id silently overwrite a fixed argument.
fn merge_args(
    args: &serde_json::Value,
    values: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let mut out = match args {
        serde_json::Value::Object(map) => map.clone(),
        _ => serde_json::Map::new(),
    };
    out.insert(
        "values".to_string(),
        serde_json::Value::Object(values.clone()),
    );
    serde_json::Value::Object(out)
}

/// Parses a `ui_panel` answer.
///
/// The answer is the `UiSpec` itself, or an object carrying it under
/// `ui_spec` / `spec` (the two spellings a manifest author reaches for).
/// Anything else is refused with the serde error, naming what was found.
pub fn parse_panel(bytes: &[u8]) -> Result<UiSpec, String> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("the panel answer is not JSON: {e}"))?;
    let candidate = if value.get("title").is_some() {
        value.clone()
    } else {
        value
            .get("ui_spec")
            .or_else(|| value.get("spec"))
            .cloned()
            .ok_or_else(|| {
                format!(
                    "the panel answer has no `title` and no `ui_spec`/`spec` key: got {}",
                    serde_json::to_string(&value).unwrap_or_default()
                )
            })?
    };
    let spec: UiSpec = serde_json::from_value(candidate)
        .map_err(|e| format!("the panel answer is not a UiSpec: {e}"))?;
    spec.validate()?;
    Ok(spec)
}

/// Parses a `viewport_overlay` answer, validating every index.
pub fn parse_overlay(bytes: &[u8]) -> Result<UiOverlayOutput, String> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("the overlay answer is not JSON: {e}"))?;
    let candidate = if value.get("positions").is_some() {
        value
    } else {
        value
            .get("overlay")
            .cloned()
            .ok_or_else(|| "the overlay answer has no `positions` and no `overlay` key".to_string())?
    };
    let out: UiOverlayOutput = serde_json::from_value(candidate)
        .map_err(|e| format!("the overlay answer is not a UiOverlayOutput: {e}"))?;
    out.validate()?;
    Ok(out)
}

/// Composites loaded `viewport_overlay` answers into a display snapshot.
///
/// # What this deliberately does not touch
///
/// `pick_positions` / `pick_cp` / `pick_tris` are left exactly as the base
/// snapshot had them. An overlay has no scalar the receipt recorded, so
/// picking it would report a value beside a case that never produced one —
/// the same rule an assembly fuselage follows. The overlay's own `report`
/// string is what it has to say, and the manager window shows it.
///
/// # Bounds
///
/// The body box grows to include the overlay, because a mod that draws a
/// wake behind the wing is drawing part of the picture and the camera must
/// frame it. The ground box is untouched: an overlay is never ground.
pub fn compose_overlays(
    base: &DisplaySnapshot,
    overlays: &[ModOverlay],
    colormap: crate::mesh_field::ColorMap,
    version: u64,
) -> DisplaySnapshot {
    use glam::Vec3;

    let mut snap = base.clone();
    snap.version = version;
    for overlay in overlays {
        let out = &overlay.output;
        let n = out.positions.len() as u32;
        let offset = snap.mesh_vertices.len() as u32;
        // One colour per vertex: the mod's own LUT when it supplied one, else
        // the view's ramp over the overlay's own value range, else its tint,
        // else the neutral body colour. A colour is never invented from a
        // value that does not exist.
        let (lo, hi) = {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for s in &out.scalars {
                lo = lo.min(*s);
                hi = hi.max(*s);
            }
            (lo, hi)
        };
        let tint = out
            .tint
            .map(|[r, g, b, a]| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0])
            .unwrap_or(crate::mesh_field::NEUTRAL_BODY_COLOUR);
        let normals = overlay_normals(out);
        for (i, normal) in normals.iter().enumerate() {
            let color = if !out.scalars.is_empty() {
                let t = if (hi - lo).abs() < f32::EPSILON {
                    0.5
                } else {
                    (out.scalars[i] - lo) / (hi - lo)
                };
                match out.colormap_lut.get((t.clamp(0.0, 1.0) * 255.0) as usize) {
                    Some([r, g, b, a]) => [
                        *r as f32 / 255.0,
                        *g as f32 / 255.0,
                        *b as f32 / 255.0,
                        *a as f32 / 255.0,
                    ],
                    None => crate::mesh_field::map_scalar(t, &colormap),
                }
            } else {
                tint
            };
            snap.mesh_vertices.push(crate::mesh_field::MeshVertex {
                pos: out.positions[i],
                normal: *normal,
                color,
                // `x = 0.0`: an overlay is modelled geometry, not ground, so the
                // shader's ground dissolve must never touch it.
                surface: [0.0, 0.0],
                // A mod that supplies a per-vertex scalar supplied a *field*, and
                // a field must be drawn unlit (`w = 1.0`) or the material shader's
                // dirt and specular would shift a value the colour bar claims to
                // represent. A tint-only overlay is modelled geometry and takes the
                // lit body path, the same as a CAD part.
                pbr: if out.scalars.is_empty() {
                    [0.25, 0.50, 0.0, 0.0]
                } else {
                    [0.0, 0.6, 0.0, 1.0]
                },
            });
            snap.bbox_min = snap.bbox_min.min(Vec3::from_array(out.positions[i]));
            snap.bbox_max = snap.bbox_max.max(Vec3::from_array(out.positions[i]));
        }
        for t in &out.triangles {
            if t.iter().all(|c| *c < n) {
                snap.mesh_indices
                    .extend_from_slice(&[t[0] + offset, t[1] + offset, t[2] + offset]);
            }
        }
        for ribbon in &out.ribbons {
            for pair in ribbon.windows(2) {
                push_overlay_ribbon(
                    &mut snap.stream_vertices,
                    pair[0],
                    pair[1],
                    tint,
                );
                snap.bbox_min = snap.bbox_min.min(Vec3::from_array(pair[0]));
                snap.bbox_max = snap.bbox_max.max(Vec3::from_array(pair[1]));
            }
        }
    }
    snap
}

/// Area-weighted vertex normals for an overlay's triangles.
///
/// A vertex no triangle uses keeps an upward normal rather than a zero one:
/// a zero normal shades as black, and the overlay would vanish against a lit
/// body for a reason nobody could see.
fn overlay_normals(out: &UiOverlayOutput) -> Vec<[f32; 3]> {
    use glam::Vec3;
    let mut normals = vec![Vec3::ZERO; out.positions.len()];
    for t in &out.triangles {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a >= normals.len() || b >= normals.len() || c >= normals.len() {
            continue;
        }
        let pa = Vec3::from_array(out.positions[a]);
        let pb = Vec3::from_array(out.positions[b]);
        let pc = Vec3::from_array(out.positions[c]);
        let n = (pb - pa).cross(pc - pa);
        normals[a] += n;
        normals[b] += n;
        normals[c] += n;
    }
    normals
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Y).to_array())
        .collect()
}

/// One ribbon segment, expanded exactly the way the streamline ribbons are.
fn push_overlay_ribbon(
    out: &mut Vec<crate::mesh_field::RibbonVertex>,
    p0: [f32; 3],
    p1: [f32; 3],
    color: [f32; 4],
) {
    use glam::Vec3;
    let a = Vec3::from_array(p0);
    let b = Vec3::from_array(p1);
    let tan = (b - a).normalize_or(Vec3::X).to_array();
    let v = |pos: [f32; 3], side: f32| crate::mesh_field::RibbonVertex {
        pos,
        tangent: tan,
        side,
        color,
    };
    out.extend_from_slice(&[
        v(p0, -1.0),
        v(p0, 1.0),
        v(p1, 1.0),
        v(p0, -1.0),
        v(p1, 1.0),
        v(p1, -1.0),
    ]);
}

/// `(min_x, max_x, min_y, max_y)` of a point set, refusing an empty one.
fn scalar_range_of(points: &[[f64; 2]]) -> (f64, f64, f64, f64) {
    let mut range = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for [x, y] in points {
        range.0 = range.0.min(*x);
        range.1 = range.1.max(*x);
        range.2 = range.2.min(*y);
        range.3 = range.3.max(*y);
    }
    range
}

/// Draws a `PlotXY` on the workspace's own styled plot.
///
/// The mod supplies points in its own units and the host draws the axes, the
/// peak marker and the readout — the same chart a first-party panel uses, so
/// a mod panel does not look like a different application.
fn plot_points(ui: &mut egui::Ui, points: &[[f64; 2]], range: (f64, f64, f64, f64), id: &str) {
    use crate::styled_plot::{styled_line_plot, StyledPlotConfig};
    let (min_x, max_x, min_y, max_y) = range;
    if points.is_empty() || !(min_x.is_finite() && max_x.is_finite()) {
        ui.label("(no points)");
        return;
    }
    let cfg = StyledPlotConfig {
        // One point is a marker, not a curve: the peak readout is still the
        // honest answer, and a plot of a single point has no span to divide by.
        show_peak: points.len() > 1,
        include_zero_y: min_y > 0.0 && min_y < (max_y - min_y),
        height: 140.0,
        ..StyledPlotConfig::default()
    };
    let series: Vec<(f64, f64)> = points.iter().map(|[x, y]| (*x, *y)).collect();
    styled_line_plot(ui, id, "extension", &series, "x", "y", &cfg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panel_answer_is_parsed_from_either_spelling_and_validated() {
        let direct = serde_json::json!({
            "title": "Mod",
            "widgets": [{ "kind": "label", "text": "hi" }]
        });
        let spec = parse_panel(direct.to_string().as_bytes()).expect("direct spec");
        assert_eq!(spec.title, "Mod");

        let nested = serde_json::json!({ "ui_spec": direct.clone() });
        let spec = parse_panel(nested.to_string().as_bytes()).expect("nested spec");
        assert_eq!(spec.widgets.len(), 1);

        // A spec with a bad widget is refused with the widget's own reason,
        // so a mod author sees "min is not below max", not "invalid JSON".
        let bad = serde_json::json!({
            "title": "Mod",
            "widgets": [{ "kind": "slider_f64", "id": "a", "label": "a",
                          "min": 5.0, "max": 1.0, "value": 2.0 }]
        });
        let err = parse_panel(bad.to_string().as_bytes()).unwrap_err();
        assert!(err.contains("is not below max"), "{err}");

        let err = parse_panel(b"{\"nothing\": 1}").unwrap_err();
        assert!(err.contains("no `title`"), "{err}");
    }

    #[test]
    fn an_overlay_with_a_bad_index_is_refused_by_index() {
        let good = serde_json::json!({
            "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "triangles": [[0, 1, 2]]
        });
        let out = parse_overlay(good.to_string().as_bytes()).expect("valid overlay");
        assert_eq!(out.triangles.len(), 1);

        let bad = serde_json::json!({
            "positions": [[0.0, 0.0, 0.0]],
            "triangles": [[0, 1, 2]]
        });
        let err = parse_overlay(bad.to_string().as_bytes()).unwrap_err();
        assert!(err.contains("references vertex 1"), "{err}");
    }

    #[test]
    fn widget_values_are_seeded_from_the_spec_and_merged_into_action_args() {
        let spec = UiSpec {
            title: "t".to_string(),
            widgets: vec![
                UiWidget::SliderF64 {
                    id: "alpha".to_string(),
                    label: "Alpha".to_string(),
                    min: -5.0,
                    max: 15.0,
                    step: None,
                    value: 4.0,
                },
                UiWidget::Checkbox {
                    id: "viscous".to_string(),
                    label: "Viscous".to_string(),
                    value: true,
                },
            ],
            actions: vec![],
        };
        let values = seed_values(&spec);
        assert_eq!(values["alpha"], 4.0);
        assert_eq!(values["viscous"], true);
        let args = merge_args(&serde_json::json!({"case": "x"}), &values);
        // The fixed argument and the live values stay in separate keys, so a
        // widget named `case` could never overwrite the manifest's `case`.
        assert_eq!(args["case"], "x");
        assert_eq!(args["values"]["alpha"], 4.0);
    }

    #[test]
    fn byte_counts_are_human_readable_and_never_invent_precision() {
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(2048), "2.0 KiB");
        assert_eq!(human_bytes(3 * 1024 * 1024), "3.0 MiB");
    }

    #[test]
    fn a_manager_that_never_opened_has_booted_nothing() {
        let manager = ExtensionsManager::new(".");
        assert!(!manager.modded());
        assert_eq!(manager.loaded_count(), 0);
        assert!(!manager.has_overlays());
    }

    /// Loading one declarative mod brings its overlay, panel and override into
    /// the manager; unloading removes all three again.
    ///
    /// This is the headless half of the `--extensions-probe` gate: the probe
    /// checks the viewport composite and writes the screenshot, and this pins
    /// the manager state the badge and the overlay key are read from.
    #[test]
    fn a_declarative_overlay_marks_modded_and_unload_removes_it() {
        let base = std::env::var_os("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp"));
        let dir = base.join(format!("bb-ui-manager-lifecycle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ext_dir = dir.join("extensions").join("user.manager_probe");
        std::fs::create_dir_all(&ext_dir).expect("create extension dir");
        std::fs::write(
            ext_dir.join("extension.json"),
            r#"{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "user.manager_probe",
  "name": "Manager probe",
  "version": "0.1.0",
  "backend": "declarative",
  "entry": "pack.json",
  "capabilities": [
    {"kind":"viewport_overlay","id":"user.manager_probe.overlay","mode":"add"},
    {"kind":"ui_panel","id":"user.manager_probe.panel","mode":"add"},
    {"kind":"solver","id":"user.manager_probe.solver","mode":"override",
     "target":"solver:builtin.vlm","priority":100}
  ],
  "license": "MIT OR Apache-2.0"
}"#,
        )
        .expect("write manifest");
        let write_pack = |dy: f32| {
            let pack = serde_json::json!({
                "ui": {"user.manager_probe.panel": {"title": "Manager probe",
                    "widgets": [{"kind": "label", "text": "probe"}]}},
                "overlays": {"user.manager_probe.overlay": {
                    "positions": [[0.0, dy, 0.0], [1.0, dy, 0.0], [0.0, 1.0 + dy, 0.0]],
                    "triangles": [[0, 1, 2]],
                    "tint": [240, 90, 50, 255]}},
                "capabilities": {"user.manager_probe.solver": {"note": "recorded, not solved"}}
            });
            std::fs::write(
                ext_dir.join("pack.json"),
                serde_json::to_string(&pack).expect("serialize pack"),
            )
            .expect("write pack");
        };
        write_pack(0.0);

        let mut manager = ExtensionsManager::new(&dir);
        manager.ensure_booted();
        // The standard profile discovers and loads the fixture at boot.
        assert_eq!(manager.loaded_count(), 1, "standard boot loads the fixture");
        assert!(manager.modded(), "the loaded override marks the registry modded");
        assert!(manager.refresh_error.is_none(), "{:?}", manager.refresh_error);
        assert_eq!(manager.overlays().len(), 1);
        assert!(manager.has_overlays());
        assert_eq!(manager.panels.len(), 1);
        let boot_key = manager.overlay_key().expect("an overlay has a key");
        let boot_pos = manager.overlays()[0].output.positions.clone();
        assert_eq!(boot_pos[0], [0.0, 0.0, 0.0]);

        manager.unload("user.manager_probe");
        assert_eq!(manager.loaded_count(), 0);
        assert!(!manager.modded(), "unload removes the override");
        assert!(manager.overlays().is_empty());
        assert!(!manager.has_overlays());
        assert!(manager.overlay_key().is_none());

        manager.load("user.manager_probe");
        assert_eq!(manager.loaded_count(), 1);
        assert!(manager.modded(), "load re-applies the override");
        assert_eq!(manager.overlays().len(), 1);
        assert!(manager.refresh_error.is_none(), "{:?}", manager.refresh_error);
        let loaded_key = manager.overlay_key().expect("reloaded overlay has a key");
        assert_ne!(loaded_key, boot_key, "a refresh changes the overlay key");

        // A reload whose answer keeps the same array lengths but moves the
        // triangle must still change the key: the viewport recomposes from it.
        write_pack(0.5);
        manager.reload("user.manager_probe");
        assert_eq!(manager.loaded_count(), 1);
        assert!(manager.modded());
        assert!(manager.refresh_error.is_none(), "{:?}", manager.refresh_error);
        assert_eq!(manager.overlays().len(), 1);
        let moved = manager.overlays()[0].output.positions.clone();
        assert_ne!(moved, boot_pos, "the reloaded pack answers moved geometry");
        assert_eq!(moved.len(), boot_pos.len(), "same vertex count on purpose");
        assert_ne!(
            manager.overlay_key(),
            Some(loaded_key),
            "same lengths, different coordinates: the key must change"
        );

        manager.unload("user.manager_probe");
        assert_eq!(manager.loaded_count(), 0);
        assert!(!manager.modded());
        assert!(manager.overlays().is_empty());
        assert!(manager.overlay_key().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Collects every glyph string egui painted in a frame, recursively.
    fn painted_text(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
        fn walk(shape: &egui::epaint::Shape, out: &mut Vec<String>) {
            match shape {
                egui::epaint::Shape::Text(text) => out.push(text.galley.text().to_string()),
                egui::epaint::Shape::Vec(shapes) => {
                    for shape in shapes {
                        walk(shape, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, &mut out);
        }
        out
    }

    /// Opening the Extensions Manager must not paint an egui ID clash.
    ///
    /// The `--extensions-probe` screenshots showed `First use / Second use of
    /// ScrollArea ID` painted over the window: two `ScrollArea::vertical()`s in
    /// the same parent `Ui` shared the default `scroll_area` salt. This renders
    /// the real window on every tab and fails if egui paints a clash message,
    /// with the window title as the positive control that the window drew.
    #[test]
    fn the_extensions_manager_window_paints_no_id_clash() {
        let base = std::env::var_os("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp"));
        let dir = base.join(format!("bb-ui-manager-clash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ext_dir = dir.join("extensions").join("user.clash_probe");
        std::fs::create_dir_all(&ext_dir).expect("create extension dir");
        std::fs::write(
            ext_dir.join("extension.json"),
            r#"{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "user.clash_probe",
  "name": "Clash probe",
  "version": "0.1.0",
  "backend": "declarative",
  "entry": "pack.json",
  "capabilities": [
    {"kind":"viewport_overlay","id":"user.clash_probe.overlay","mode":"add"},
    {"kind":"ui_panel","id":"user.clash_probe.panel","mode":"add"},
    {"kind":"solver","id":"user.clash_probe.solver","mode":"override",
     "target":"solver:builtin.vlm","priority":100}
  ],
  "license": "MIT OR Apache-2.0"
}"#,
        )
        .expect("write manifest");
        let pack = serde_json::json!({
            "ui": {"user.clash_probe.panel": {"title": "Clash probe panel",
                "widgets": [{"kind": "label", "text": "probe"}]}},
            "overlays": {"user.clash_probe.overlay": {
                "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "triangles": [[0, 1, 2]],
                "tint": [240, 90, 50, 255]}},
            "capabilities": {"user.clash_probe.solver": {"note": "recorded, not solved"}}
        });
        std::fs::write(
            ext_dir.join("pack.json"),
            serde_json::to_string(&pack).expect("serialize pack"),
        )
        .expect("write pack");

        let mut manager = ExtensionsManager::new(&dir);
        manager.ensure_booted();
        assert!(manager.modded(), "the fixture's override is active at boot");
        let mut open = true;
        let ctx = egui::Context::default();
        let run_frame = |manager: &mut ExtensionsManager, open: &mut bool| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1100.0, 760.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                let ctx = ui.ctx().clone();
                manager.show(&ctx, open);
            });
            let texts = painted_text(&out.shapes);
            // No renderer here: acknowledge the atlas deltas so `FullOutput`
            // does not panic on drop.
            out.textures_delta.clear();
            texts
        };
        for tab in [
            ManagerTab::Extensions,
            ManagerTab::Panels,
            ManagerTab::Overlay,
        ] {
            manager.tab = tab;
            // Two frames: the first lays the window out, the second paints it.
            let _ = run_frame(&mut manager, &mut open);
            let texts = run_frame(&mut manager, &mut open);
            assert!(
                texts.iter().any(|t| t.contains("Extensions")),
                "the window is painted on tab {tab:?}"
            );
            let clashes: Vec<&String> = texts
                .iter()
                .filter(|t| t.contains("use of ScrollArea ID") || t.contains("Double use of"))
                .collect();
            assert!(
                clashes.is_empty(),
                "egui painted an ID clash on tab {tab:?}: {clashes:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P2-3 gate: a loaded mod `asset_pack` with a 256-row LUT is offered by the
    /// manager and colours the mesh field through the same `map_scalar` the
    /// built-in ramps use; unloading removes it and the built-in ramp is
    /// unchanged.
    ///
    /// The check runs the real boot path (`ensure_booted` -> `refresh` ->
    /// `registry.invoke` on the `asset_pack` slot), builds the palette with
    /// `ColorMap::from_mod_lut` exactly as the ComboBox does, and maps
    /// scalars through `mesh_field::map_scalar`. It also pins the refusal of a
    /// short LUT and that the project spelling of a mod ramp is absent.
    #[test]
    fn a_mod_color_lut_is_offered_selectable_and_removed_on_unload() {
        use crate::mesh_field::{map_scalar, ColorMap};

        let base = std::env::var_os("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp"));
        let dir = base.join(format!("bb-ui-colormap-lut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ext_dir = dir.join("extensions").join("user.lut_probe");
        std::fs::create_dir_all(&ext_dir).expect("create extension dir");
        std::fs::write(
            ext_dir.join("extension.json"),
            r#"{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "user.lut_probe",
  "name": "LUT probe",
  "version": "0.1.0",
  "backend": "declarative",
  "entry": "pack.json",
  "capabilities": [
    {"kind":"asset_pack","id":"user.lut_probe.rainbow","mode":"add"}
  ],
  "license": "MIT OR Apache-2.0"
}"#,
        )
        .expect("write manifest");
        // Row i is `[i, 255 - i, 7, 255]`: every row is distinct so a wrong
        // lookup index cannot pass.
        let rows: Vec<[u8; 4]> = (0..256)
            .map(|i| [i as u8, (255 - i) as u8, 7, 255])
            .collect();
        let pack = serde_json::json!({
            "color_maps": {"user.lut_probe.rainbow": rows.clone()}
        });
        std::fs::write(
            ext_dir.join("pack.json"),
            serde_json::to_string(&pack).expect("serialize pack"),
        )
        .expect("write pack");

        let mut manager = ExtensionsManager::new(&dir);
        manager.ensure_booted();
        assert_eq!(manager.loaded_count(), 1, "standard boot loads the fixture");
        assert!(manager.refresh_error.is_none(), "{:?}", manager.refresh_error);
        let maps = manager.color_maps();
        assert_eq!(maps.len(), 1, "the loaded pack's LUT is offered");
        assert_eq!(maps[0].ext_id, "user.lut_probe");
        assert_eq!(maps[0].address, "asset_pack:user.lut_probe.rainbow");
        assert_eq!(maps[0].name, "user.lut_probe.rainbow");
        assert_eq!(maps[0].rows.len(), 256);

        let cm = ColorMap::from_mod_lut(&maps[0].ext_id, &maps[0].name, &maps[0].rows)
            .expect("the manager's 256-row LUT builds a palette");
        assert!(cm.is_mod_lut());
        assert_eq!(
            cm.mod_source(),
            Some(("user.lut_probe", "user.lut_probe.rainbow"))
        );
        assert_eq!(cm.name(), "user.lut_probe.rainbow (mod user.lut_probe)");
        assert_eq!(
            cm.builtin_project_str(),
            None,
            "a project file names only the three built-in ramps"
        );
        // A scalar picks the mod's own row (the same rule an overlay LUT uses),
        // at both ends and in the middle.
        for i in [0_usize, 1, 64, 128, 254, 255] {
            let t = (i as f32 + 0.5) / 255.0;
            let got = map_scalar(t, &cm);
            let [r, g, b, a] = rows[i];
            assert_eq!(
                got,
                [
                    r as f32 / 255.0,
                    g as f32 / 255.0,
                    b as f32 / 255.0,
                    a as f32 / 255.0,
                ],
                "row {i} at t = {t}"
            );
        }
        // Clamped outside [0, 1] to the first and last row, never panicking.
        assert_eq!(map_scalar(-1.0, &cm), map_scalar(0.0, &cm));
        assert_eq!(map_scalar(2.0, &cm), map_scalar(1.0, &cm));

        // A short LUT is refused naming both counts; `parse_color_lut` refuses
        // it before the selector ever builds a `ColorMap`.
        let short = &rows[..255];
        let err = ColorMap::from_mod_lut("user.lut_probe", "short", short).unwrap_err();
        assert!(
            err.contains("255") && err.contains("256"),
            "the refusal names the count and the requirement: {err}"
        );
        let err = parse_color_lut(serde_json::to_string(short).unwrap().as_bytes()).unwrap_err();
        assert!(err.contains("255") && err.contains("256"), "{err}");

        // The built-in ramp is untouched by any of this.
        let viridis_half = map_scalar(0.5, &ColorMap::Viridis);
        assert_eq!(
            ColorMap::Viridis.name(),
            "Viridis",
            "built-in names stay as they were"
        );
        assert_eq!(
            ColorMap::Viridis.builtin_project_str(),
            Some("viridis")
        );

        // Unload removes the palette from the selector; the built-in view is
        // unchanged and a fresh boot/load offers the LUT again.
        manager.unload("user.lut_probe");
        assert_eq!(manager.loaded_count(), 0);
        assert!(manager.color_maps().is_empty(), "unload removes the mod LUT");
        assert!(!manager.modded());
        assert_eq!(map_scalar(0.5, &ColorMap::Viridis), viridis_half);
        manager.load("user.lut_probe");
        assert_eq!(manager.color_maps().len(), 1, "load re-offers the LUT");
        // The previously built palette owns its table, so a view still
        // coloured by it does not change under the user when the mod unloads.
        manager.unload("user.lut_probe");
        let t = 100.5_f32 / 255.0;
        assert_eq!(
            map_scalar(t, &cm),
            [
                100.0 / 255.0,
                155.0 / 255.0,
                7.0 / 255.0,
                255.0 / 255.0
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
