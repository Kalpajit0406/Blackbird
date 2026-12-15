//! The one adapter between a mod `live_stepper` capability and the registry.
//!
//! `blackbird-live` owns [`DynamicLiveStepper`] and cannot depend on this
//! crate (this crate depends on the solver crates the live tier already uses),
//! so the bridge names one narrow trait, [`blackbird_live::LiveStepperHost`],
//! and this module implements it on a shared registry handle:
//! [`SharedLiveHost`].
//!
//! # Why a shared handle
//!
//! A `LiveHandle` runs its stepper on a worker thread, so the host it calls
//! must be `Send + 'static`. The registry is still owned by the UI thread (the
//! Extensions Manager loads and unloads mods while a live session runs), so
//! both sides hold the same `Arc<Mutex<ExtensionRegistry>>`: the worker locks
//! it for the length of one capability call, the manager locks it for one
//! lifecycle call. An `unload` therefore takes effect on the very next step:
//! the slot's layer is gone and `invoke` answers "no capability provides this
//! id", which the bridge records on the live handle by address.
//!
//! # Unload restores the built-in stepper
//!
//! A mod that *overrides* `live_stepper:builtin.<name>` is layered over a slot
//! whose first-party implementation lives in `blackbird-live`, not in the
//! registry. [`edited_live_stepper`] is the single question "is a mod
//! answering this built-in slot right now?"; when it answers `None` the UI
//! builds the crate's own stepper, which was never touched by the mod.

use std::sync::{Arc, Mutex};

use blackbird_core::CancelToken;
use blackbird_live::dynamic::{DynamicLiveStepper, LiveStepperHost};
use blackbird_live::LiveError;

use blackbird_ext_abi::CapabilityKind;

use crate::registry::ExtensionRegistry;

/// A cloneable handle to a registry shared with the live worker thread.
#[derive(Clone)]
pub struct SharedLiveHost {
    registry: Arc<Mutex<ExtensionRegistry>>,
}

impl SharedLiveHost {
    pub fn new(registry: Arc<Mutex<ExtensionRegistry>>) -> Self {
        Self { registry }
    }

    /// The shared registry behind this handle.
    pub fn registry_arc(&self) -> &Arc<Mutex<ExtensionRegistry>> {
        &self.registry
    }

    /// Builds a [`DynamicLiveStepper`] for a loaded `live_stepper` capability.
    ///
    /// Refused before any call when:
    ///
    /// - no slot has `address` (a typo, or an extension that was never loaded);
    /// - the slot is not a `live_stepper` capability (a solver would be asked
    ///   the live-stepper protocol, which it does not speak);
    /// - the slot has no active layer (it is the first-party slot alone, and
    ///   the built-in stepper runs in `blackbird-live`, not through the
    ///   registry — select the builtin mode instead).
    ///
    /// Once the slot resolves, the capability's own `describe` answer is
    /// validated by `DynamicLiveStepper::new`: an invalid `dt_s`, a missing
    /// name or a non-finite number is refused there, with the address.
    pub fn stepper(&self, address: &str) -> Result<DynamicLiveStepper<Self>, LiveError> {
        let refusal = {
            let registry = self.registry.lock().map_err(|_| {
                LiveError::Solver(format!(
                    "live_stepper `{address}`: the extension registry lock was poisoned by an \
                     earlier panic, so the mod cannot be called safely"
                ))
            })?;
            match registry.slot(address) {
                None => Some(format!(
                    "live_stepper `{address}`: no such capability is loaded. `blackbird ext \
                     list` shows what discovery found and what is live"
                )),
                Some(slot) if slot.kind != CapabilityKind::LiveStepper => Some(format!(
                    "live_stepper `{address}`: `{}` is a `{}` capability, not a `live_stepper`",
                    slot.address,
                    slot.kind.as_str()
                )),
                Some(slot) => match slot.active() {
                    Some(layer) => {
                        if registry
                            .entry(&layer.ext_id)
                            .map(|e| e.is_loaded())
                            .unwrap_or(false)
                        {
                            None
                        } else {
                            Some(format!(
                                "live_stepper `{address}`: the layer is from `{}`, which is not \
                                 loaded",
                                layer.ext_id
                            ))
                        }
                    }
                    None => Some(format!(
                        "live_stepper `{address}`: no loaded extension answers this slot; the \
                         first-party stepper runs in `blackbird-live` and is selected as a \
                         builtin live mode, not through the registry"
                    )),
                },
            }
        };
        if let Some(reason) = refusal {
            return Err(LiveError::Solver(reason));
        }
        DynamicLiveStepper::new(address, Arc::new(Mutex::new(self.clone())))
    }
}

impl LiveStepperHost for SharedLiveHost {
    fn invoke(&mut self, address: &str, request_json: &[u8]) -> Result<Vec<u8>, String> {
        let mut registry = self.registry.lock().map_err(|_| {
            "the extension registry lock was poisoned by an earlier panic, so the mod cannot \
             be called safely"
                .to_string()
        })?;
        registry
            .invoke(address, request_json, &CancelToken::never())
            .map_err(|e| e.to_string())
    }
}

/// The address a loaded extension answers `builtin_id`'s slot at, or `None`
/// when the first-party stepper is the one that runs.
///
/// `builtin_id` is the bare slot id (`"builtin.poiseuille"`), not the address.
/// Only an *edit* (`override`/`wrap`) counts: an additive extension next to a
/// built-in stepper does not change what that built-in mode runs, the same
/// rule `intercept_for` applies to solvers.
pub fn edited_live_stepper(registry: &ExtensionRegistry, builtin_id: &str) -> Option<String> {
    let address = format!("live_stepper:{builtin_id}");
    registry
        .slot(&address)
        .filter(|slot| slot.is_edited())
        .map(|slot| slot.address.clone())
}

/// One mod-provided `live_stepper` capability a UI can offer as a live mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveStepperChoice {
    /// The extension that owns the active layer.
    pub ext_id: String,
    /// The capability address to pass to [`SharedLiveHost::stepper`].
    pub address: String,
}

/// Every loaded extension's `live_stepper` capability that currently answers,
/// in address order.
///
/// A slot with no active layer is a first-party slot alone (there is nothing
/// to call through the registry) and is left out. A mod overriding a builtin
/// slot appears here under the slot's address, which is also the address the
/// built-in mode picks up through [`edited_live_stepper`].
pub fn loaded_live_steppers(registry: &ExtensionRegistry) -> Vec<LiveStepperChoice> {
    registry
        .slots()
        .filter(|slot| slot.kind == CapabilityKind::LiveStepper && slot.active().is_some())
        .filter_map(|slot| {
            slot.active().map(|layer| LiveStepperChoice {
                ext_id: layer.ext_id.clone(),
                address: slot.address.clone(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::BootProfile;
    use blackbird_ext_abi::CapabilityMode;
    use crate::scaffold::{scaffold_extension, ScaffoldRequest};
    use blackbird_ext_abi::BackendKind;
    use std::path::Path;

    fn temp_root(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("bb-live-host-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("extensions")).expect("create root");
        dir
    }

    fn write_mod(root: &Path, id: &str, mode: CapabilityMode, target: Option<&str>) {
        let dir = root.join("extensions").join(id);
        let abi = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .join("blackbird-ext-abi");
        scaffold_extension(&ScaffoldRequest {
            id: id.to_string(),
            name: None,
            backend: BackendKind::Rune,
            kind: CapabilityKind::parse("live_stepper").expect("live_stepper kind"),
            mode,
            target: target.map(str::to_string),
            out_dir: dir.clone(),
            description: Some("live host unit test fixture".to_string()),
            abi_path: Some(abi.display().to_string().replace('\\', "/")),
        })
        .expect("scaffold");
    }

    fn discovered(root: &Path) -> ExtensionRegistry {
        let mut registry = ExtensionRegistry::new(root);
        registry.set_profile(BootProfile::CoreOnly);
        registry.discover();
        registry
    }

    /// `stepper` refuses an address that is not a loaded live_stepper
    /// capability, and accepts one that is — before the mod's describe runs.
    #[test]
    fn stepper_refuses_an_unknown_or_wrong_kind_address_by_name() {
        let root = temp_root("unknown");
        write_mod(&root, "user.live.host", CapabilityMode::Add, None);
        let mut registry = discovered(&root);
        // `builtin.poiseuille` exists as a first-party slot with no layer:
        // the built-in stepper is not reachable through the registry.
        assert!(
            registry.slot("live_stepper:builtin.poiseuille").is_some(),
            "the fixture needs a CoreOnly or builtin slot table; if this fails the test \
             host was built without the `builtins` feature"
        );
        let host = SharedLiveHost::new(Arc::new(Mutex::new(registry)));
        let err = host
            .stepper("live_stepper:builtin.poiseuille")
            .err()
            .expect("a built-in slot with no layer cannot be called through the registry");
        let text = err.to_string();
        assert!(text.contains("live_stepper:builtin.poiseuille"), "{text}");
        assert!(text.contains("no loaded extension"), "{text}");

        let err = host
            .stepper("live_stepper:user.nobody.step")
            .err()
            .expect("an unknown address is refused");
        assert!(err.to_string().contains("no such capability"), "{err}");

        // Load the mod, then the address resolves as a live_stepper slot and
        // the built-in slot still has no layer.
        {
            let mut reg = host.registry_arc().lock().expect("lock");
            reg.load("user.live.host").expect("load");
            assert_eq!(
                loaded_live_steppers(&reg),
                vec![LiveStepperChoice {
                    ext_id: "user.live.host".to_string(),
                    address: "live_stepper:user.live.host.main".to_string(),
                }]
            );
            assert_eq!(
                edited_live_stepper(&reg, "builtin.poiseuille"),
                None,
                "an additive mod does not change the built-in mode"
            );
        }
        // The scaffolded Rune body answers a fixed object, not the protocol,
        // so describe is refused by `DynamicLiveStepper::new` naming the
        // address — not accepted as a zero stepper.
        let err = host
            .stepper("live_stepper:user.live.host.main")
            .err()
            .expect("a non-protocol answer is refused");
        assert!(err.to_string().contains("user.live.host"), "{err}");
        std::fs::remove_dir_all(&root).ok();
    }

    /// An override of `live_stepper:builtin.poiseuille` is reported by
    /// `edited_live_stepper` while loaded and disappears on unload.
    #[test]
    fn an_override_of_a_builtin_slot_is_reported_until_unload() {
        let root = temp_root("override");
        write_mod(
            &root,
            "user.live.override",
            CapabilityMode::Override,
            Some("live_stepper:builtin.poiseuille"),
        );
        let mut registry = discovered(&root);
        assert_eq!(edited_live_stepper(&registry, "builtin.poiseuille"), None);
        registry.load("user.live.override").expect("load");
        assert_eq!(
            edited_live_stepper(&registry, "builtin.poiseuille").as_deref(),
            Some("live_stepper:builtin.poiseuille")
        );
        let choices = loaded_live_steppers(&registry);
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].ext_id, "user.live.override");
        assert_eq!(choices[0].address, "live_stepper:builtin.poiseuille");
        registry.unload("user.live.override").expect("unload");
        assert_eq!(
            edited_live_stepper(&registry, "builtin.poiseuille"),
            None,
            "unload restores the first-party stepper as the active answer"
        );
        assert!(loaded_live_steppers(&registry).is_empty());
        std::fs::remove_dir_all(&root).ok();
    }
}
