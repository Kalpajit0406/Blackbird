//! The bridge that lets a **loaded extension** supply a sub-solver hook.
//!
//! `solver_closure` is the in-process seam: a Rust `dyn Trait` handed to a
//! solver. This module is the out-of-process one. It turns a hook *point* into
//! JSON, asks the host's capability for that hook slot, and parses the answer
//! back into the typed *edit*. The solver then validates the edit with the same
//! `require_finite` / `require_at_least` / `require_span` guards an in-process
//! hook is held to, so a Rune script, a WASM module and a native DLL are all
//! checked in one place.
//!
//! # Why the point is the argument
//!
//! The argument a hook receives is the whole point — including the built-in
//! value it may be adjusting (`nu_t_builtin_m2_s`, `coefficient_builtin`,
//! `base_increment_rad`, `builtin_would_transition`). That is why a hook slot
//! cannot meaningfully carry a `wrap` layer: the "inner" answer is *in the
//! payload*, not behind an invoker. The host refuses a `wrap` on a hook slot by
//! name rather than silently treating it as an override.
//!
//! # The answer schema
//!
//! | Hook | Answer |
//! |---|---|
//! | [`IblTransitionHook`] | `{"decision": "builtin" \| "laminar" \| "turbulent"}` |
//! | [`PostStallHook`] | `{"cl": .., "cd": .., "cm_quarter_chord": .., "attached_flow": .., "note": ..}` |
//! | [`StationIncidenceHook`] | `{"increment_rad": [..]}` — `n_span` entries |
//! | [`WakeVelocityHook`] | `{"mean_slipstream_m_s": .., "note": ..}` |
//! | [`TurbulenceClosureHook`] | `{"nu_t_m2_s": [..]}` — one entry per cell |
//! | [`WallLawHook`] | `{"coefficient": ..}` |
//!
//! Every answer struct is `deny_unknown_fields`: a misspelled key is refused by
//! name instead of leaving the field at `None` and reading as "the hook had
//! nothing to say".

use std::cell::RefCell;

use blackbird_core::CancelToken;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::extension::SceneExtensionHost;
use crate::solver_closure::{
    HookError, IblTransitionHook, IblTransitionPoint, PostStallEdit, PostStallHook, PostStallPoint,
    StationIncidenceHook, StationIncidencePoint, TransitionDecision, TurbulenceClosureEdit,
    TurbulenceClosureHook, TurbulenceClosurePoint, WakeVelocityEdit, WakeVelocityHook,
    WakeVelocityPoint, WallLawEdit, WallLawHook, WallLawPoint,
};

/// One first-party hook slot an extension may answer.
///
/// The address is the `solver_closure:` slot the registry already carries; a mod
/// attaches its capability to that slot with `add` or `override`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookId {
    IblTransition,
    PostStall,
    StationIncidence,
    WakeVelocity,
    TurbulenceClosure,
    WallLaw,
}

impl HookId {
    /// Every hook the solvers call, in table order.
    pub const ALL: [HookId; 6] = [
        HookId::IblTransition,
        HookId::PostStall,
        HookId::StationIncidence,
        HookId::WakeVelocity,
        HookId::TurbulenceClosure,
        HookId::WallLaw,
    ];

    /// The capability address a mod attaches to.
    pub fn address(self) -> &'static str {
        match self {
            HookId::IblTransition => "solver_closure:builtin.ibl_transition",
            HookId::PostStall => "solver_closure:builtin.post_stall",
            HookId::StationIncidence => "solver_closure:builtin.station_incidence",
            HookId::WakeVelocity => "solver_closure:builtin.wake_velocity",
            HookId::TurbulenceClosure => "solver_closure:builtin.turbulence_closure",
            HookId::WallLaw => "solver_closure:builtin.wall_law",
        }
    }

    fn index(self) -> usize {
        match self {
            HookId::IblTransition => 0,
            HookId::PostStall => 1,
            HookId::StationIncidence => 2,
            HookId::WakeVelocity => 3,
            HookId::TurbulenceClosure => 4,
            HookId::WallLaw => 5,
        }
    }
}

/// The resolved hook addresses for one scene run.
///
/// Resolution happens **before** the bridge takes the host, because asking
/// "which extension answers this slot?" is a shared borrow and answering it is a
/// mutable one.
pub type HookAddresses = [Option<String>; 6];

/// Every hook slot a host says it can answer, resolved once per run.
pub fn resolve_hook_addresses(
    host: &dyn SceneExtensionHost,
) -> Result<HookAddresses, String> {
    let mut out: HookAddresses = Default::default();
    for id in HookId::ALL {
        out[id.index()] = host.hook_address(id.address())?;
    }
    Ok(out)
}

/// Adapts the host's capabilities to the six typed hook traits.
///
/// The host sits behind a [`RefCell`] because a hook call has to re-enter it
/// (`answer` needs `&mut`) while the solver holds the hook by shared reference.
/// The calls are strictly nested — a hook answers, returns, the solve continues —
/// so the borrow is never taken twice at once; `try_borrow_mut` turns a bug
/// there into a named error instead of a panic.
pub struct HostHooks<'a, 'host> {
    bridge: Option<&'a RefCell<&'a mut (dyn SceneExtensionHost + 'host)>>,
    cancel: &'a CancelToken,
    addresses: &'a HookAddresses,
}

impl<'a, 'host> HostHooks<'a, 'host> {
    pub fn new(
        bridge: Option<&'a RefCell<&'a mut (dyn SceneExtensionHost + 'host)>>,
        cancel: &'a CancelToken,
        addresses: &'a HookAddresses,
    ) -> Self {
        Self {
            bridge,
            cancel,
            addresses,
        }
    }

    /// True when a loaded extension answers this hook.
    pub fn has(&self, id: HookId) -> bool {
        self.addresses[id.index()].is_some()
    }

    fn address(&self, id: HookId) -> Option<&str> {
        self.addresses[id.index()].as_deref()
    }

    /// The hook's name in every error and in the run's `hook_note`.
    fn name_of(&self, id: HookId) -> &str {
        self.address(id).unwrap_or("solver_closure:<unresolved>")
    }

    /// Asks the host for one edit, or `Ok(None)` when nothing answers the slot.
    fn ask<P, A>(&self, id: HookId, point: &P, schema: &str) -> Result<Option<A>, HookError>
    where
        P: Serialize + ?Sized,
        A: DeserializeOwned,
    {
        let Some(address) = self.address(id) else {
            return Ok(None);
        };
        let name = self.name_of(id);
        let args = serde_json::to_vec(point).map_err(|e| {
            HookError::refused(
                name,
                format!("the hook point could not be serialized: {e}"),
            )
        })?;
        let Some(bridge) = self.bridge else {
            return Err(HookError::refused(
                name,
                "this host resolved the hook but installed no bridge to call it through",
            ));
        };
        let mut guard = bridge.try_borrow_mut().map_err(|_| {
            HookError::refused(
                name,
                "the extension host is already borrowed by another hook call; a hook may not \
                 re-enter its own host",
            )
        })?;
        let bytes = guard
            .answer(address, &args, self.cancel)
            .map_err(|e| HookError::refused(name, format!("the extension refused: {e}")))?;
        drop(guard);
        serde_json::from_slice(&bytes).map(Some).map_err(|e| {
            HookError::refused(
                name,
                format!("its answer does not match the hook schema: {e}. This hook answers {schema}"),
            )
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionAnswer {
    decision: TransitionDecision,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IncrementAnswer {
    increment_rad: Vec<f64>,
}

impl IblTransitionHook for HostHooks<'_, '_> {
    fn name(&self) -> &str {
        self.name_of(HookId::IblTransition)
    }

    fn decide(&self, point: &IblTransitionPoint<'_>) -> Result<TransitionDecision, HookError> {
        match self.ask::<_, DecisionAnswer>(
            HookId::IblTransition,
            point,
            "`{\"decision\": \"builtin\" | \"laminar\" | \"turbulent\"}`",
        )? {
            Some(a) => Ok(a.decision),
            None => Ok(TransitionDecision::Builtin),
        }
    }
}

impl PostStallHook for HostHooks<'_, '_> {
    fn name(&self) -> &str {
        self.name_of(HookId::PostStall)
    }

    fn adjust(&self, point: &PostStallPoint<'_>) -> Result<PostStallEdit, HookError> {
        Ok(self
            .ask::<_, PostStallEdit>(
                HookId::PostStall,
                point,
                "any of `cl`, `cd`, `cm_quarter_chord`, `attached_flow`, `note`",
            )?
            .unwrap_or_default())
    }
}

impl StationIncidenceHook for HostHooks<'_, '_> {
    fn name(&self) -> &str {
        self.name_of(HookId::StationIncidence)
    }

    fn increment_rad(&self, point: &StationIncidencePoint<'_>) -> Result<Vec<f64>, HookError> {
        match self.ask::<_, IncrementAnswer>(
            HookId::StationIncidence,
            point,
            "`{\"increment_rad\": [..]}` with one entry per span station",
        )? {
            Some(a) => Ok(a.increment_rad),
            // No extension answers this slot: an all-zero increment is the
            // unmodified lattice, which is exactly what no hook means here.
            None => Ok(vec![0.0; point.n_span]),
        }
    }
}

impl WakeVelocityHook for HostHooks<'_, '_> {
    fn name(&self) -> &str {
        self.name_of(HookId::WakeVelocity)
    }

    fn adjust(&self, point: &WakeVelocityPoint<'_>) -> Result<WakeVelocityEdit, HookError> {
        Ok(self
            .ask::<_, WakeVelocityEdit>(
                HookId::WakeVelocity,
                point,
                "`{\"mean_slipstream_m_s\": .., \"note\": ..}`",
            )?
            .unwrap_or_default())
    }
}

impl TurbulenceClosureHook for HostHooks<'_, '_> {
    fn name(&self) -> &str {
        self.name_of(HookId::TurbulenceClosure)
    }

    fn eddy_viscosity(
        &self,
        point: &TurbulenceClosurePoint<'_>,
    ) -> Result<TurbulenceClosureEdit, HookError> {
        Ok(self
            .ask::<_, TurbulenceClosureEdit>(
                HookId::TurbulenceClosure,
                point,
                "`{\"nu_t_m2_s\": [..]}` with one entry per cell",
            )?
            .unwrap_or_default())
    }
}

impl WallLawHook for HostHooks<'_, '_> {
    fn name(&self) -> &str {
        self.name_of(HookId::WallLaw)
    }

    fn shear_coefficient(&self, point: &WallLawPoint<'_>) -> Result<WallLawEdit, HookError> {
        Ok(self
            .ask::<_, WallLawEdit>(
                HookId::WallLaw,
                point,
                "`{\"coefficient\": ..}`",
            )?
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host that answers one slot with a fixed JSON body and records the
    /// arguments it was given.
    struct FakeHost {
        slot: &'static str,
        answer: Vec<u8>,
        seen: usize,
        last_args: Vec<u8>,
    }

    impl SceneExtensionHost for FakeHost {
        fn applied_for_scene(
            &self,
            _scene: &blackbird_core::CaseScene,
        ) -> Vec<blackbird_core::AppliedExtension> {
            Vec::new()
        }
        fn intercept_for(
            &self,
            _solver: &blackbird_core::SolverChoice,
        ) -> Result<Option<String>, String> {
            Ok(None)
        }
        fn answer(
            &mut self,
            address: &str,
            args_json: &[u8],
            _cancel: &CancelToken,
        ) -> Result<Vec<u8>, String> {
            assert_eq!(address, self.slot);
            self.seen += 1;
            self.last_args = args_json.to_vec();
            Ok(self.answer.clone())
        }
        fn hook_address(&self, slot: &str) -> Result<Option<String>, String> {
            Ok((slot == self.slot).then(|| slot.to_string()))
        }
    }

    fn wall_point() -> WallLawPoint<'static> {
        WallLawPoint {
            law: "log",
            u_tangential_m_s: [1.0, 0.0, 0.0],
            area_m2: 1.0,
            wall_distance_m: 0.01,
            mu_eff_pa_s: 1e-5,
            nu_m2_s: 1e-6,
            coefficient_builtin: 0.3,
            u_tau_m_s: 0.05,
            y_plus: 40.0,
        }
    }

    fn ibl_point() -> IblTransitionPoint<'static> {
        IblTransitionPoint {
            side: "upper",
            x_over_c: 0.3,
            s_local_m: 0.1,
            ue_m_s: 30.0,
            theta_m: 1e-4,
            h: 2.4,
            re_theta: 400.0,
            n_amp: 6.0,
            lambda: 0.1,
            n_crit: 9.0,
            tripped_by_x: false,
            sustained_separation: false,
            builtin_would_transition: false,
        }
    }

    #[test]
    fn a_host_that_answers_no_hook_slot_resolves_all_off() {
        let host = FakeHost {
            slot: "solver_closure:builtin.never",
            answer: b"{}".to_vec(),
            seen: 0,
            last_args: Vec::new(),
        };
        let addrs = resolve_hook_addresses(&host).unwrap();
        assert!(addrs.iter().all(|a| a.is_none()));
        let cancel = CancelToken::never();
        let hooks = HostHooks::new(None, &cancel, &addrs);
        for id in HookId::ALL {
            assert!(!hooks.has(id), "{id:?}");
        }
    }

    #[test]
    fn a_wall_law_answer_survives_the_round_trip_and_the_point_carries_the_builtin() {
        let mut fake = FakeHost {
            slot: HookId::WallLaw.address(),
            answer: br#"{"coefficient":0.6}"#.to_vec(),
            seen: 0,
            last_args: Vec::new(),
        };
        let addrs = resolve_hook_addresses(&fake).unwrap();
        assert_eq!(
            addrs[HookId::WallLaw.index()].as_deref(),
            Some(HookId::WallLaw.address())
        );
        let cancel = CancelToken::never();
        let bridge = RefCell::new(&mut fake as &mut dyn SceneExtensionHost);
        let hooks = HostHooks::new(Some(&bridge), &cancel, &addrs);
        let edit = WallLawHook::shear_coefficient(&hooks, &wall_point()).unwrap();
        assert_eq!(edit.coefficient, Some(0.6));
        // No `drop(hooks)`: `HostHooks` owns no resource, so dropping it is a
        // no-op that clippy rightly refuses to see (`drop_non_drop`). The
        // borrow of `fake` still ends here, because this is the last use of
        // `hooks` and `bridge`.
        assert_eq!(fake.seen, 1, "the host was asked exactly once");
        // The argument is the point, and it carries the built-in value so a mod
        // can adjust it rather than re-derive it.
        let sent: serde_json::Value = serde_json::from_slice(&fake.last_args).unwrap();
        assert_eq!(sent["coefficient_builtin"], serde_json::json!(0.3));
        assert_eq!(sent["y_plus"], serde_json::json!(40.0));
    }

    #[test]
    fn a_misspelled_answer_key_is_refused_rather_than_read_as_no_edit() {
        let mut fake = FakeHost {
            slot: HookId::WallLaw.address(),
            answer: br#"{"coeficient":0.6}"#.to_vec(),
            seen: 0,
            last_args: Vec::new(),
        };
        let addrs = resolve_hook_addresses(&fake).unwrap();
        let cancel = CancelToken::never();
        let bridge = RefCell::new(&mut fake as &mut dyn SceneExtensionHost);
        let hooks = HostHooks::new(Some(&bridge), &cancel, &addrs);
        let err = WallLawHook::shear_coefficient(&hooks, &wall_point()).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("coeficient"), "{text}");
        assert!(text.contains("does not match the hook schema"), "{text}");
    }

    #[test]
    fn a_bad_decision_string_is_refused_by_name() {
        let mut fake = FakeHost {
            slot: HookId::IblTransition.address(),
            answer: br#"{"decision":"tripped"}"#.to_vec(),
            seen: 0,
            last_args: Vec::new(),
        };
        let addrs = resolve_hook_addresses(&fake).unwrap();
        let cancel = CancelToken::never();
        let bridge = RefCell::new(&mut fake as &mut dyn SceneExtensionHost);
        let hooks = HostHooks::new(Some(&bridge), &cancel, &addrs);
        let err = IblTransitionHook::decide(&hooks, &ibl_point()).unwrap_err();
        assert!(err.to_string().contains("tripped"), "{err}");
    }

    #[test]
    fn an_extension_that_refuses_stops_the_hook_naming_the_slot() {
        let mut fake = FakeHost {
            slot: HookId::TurbulenceClosure.address(),
            answer: br#"{"nu_t_m2_s":[]}"#.to_vec(),
            seen: 0,
            last_args: Vec::new(),
        };
        let addrs = resolve_hook_addresses(&fake).unwrap();
        let cancel = CancelToken::never();
        let bridge = RefCell::new(&mut fake as &mut dyn SceneExtensionHost);
        struct Refuser;
        impl SceneExtensionHost for Refuser {
            fn applied_for_scene(
                &self,
                _s: &blackbird_core::CaseScene,
            ) -> Vec<blackbird_core::AppliedExtension> {
                Vec::new()
            }
            fn intercept_for(
                &self,
                _s: &blackbird_core::SolverChoice,
            ) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn answer(
                &mut self,
                _a: &str,
                _b: &[u8],
                _c: &CancelToken,
            ) -> Result<Vec<u8>, String> {
                Err("my closure needs the freestream".to_string())
            }
            fn hook_address(&self, slot: &str) -> Result<Option<String>, String> {
                Ok((slot == HookId::TurbulenceClosure.address()).then(|| slot.to_string()))
            }
        }
        let mut refuser = Refuser;
        let rbridge = RefCell::new(&mut refuser as &mut dyn SceneExtensionHost);
        let rhooks = HostHooks::new(Some(&rbridge), &cancel, &addrs);
        let point = TurbulenceClosurePoint {
            model: "Spalart-Allmaras (one-equation transport)",
            nu_m2_s: 1e-5,
            strain_inv_s: &[1.0],
            wall_distance_m: &[0.01],
            k_m2_s2: &[],
            omega_per_s: &[],
            nu_t_builtin_m2_s: &[1e-4],
        };
        let err = TurbulenceClosureHook::eddy_viscosity(&rhooks, &point).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("needs the freestream"), "{text}");
        assert!(
            text.contains(HookId::TurbulenceClosure.address()),
            "the error must name the slot: {text}"
        );
        let _ = bridge;
    }

    #[test]
    fn no_extension_on_a_slot_gives_the_built_in_answers_not_an_edit() {
        let cancel = CancelToken::never();
        let addrs: HookAddresses = Default::default();
        let hooks = HostHooks::new(None, &cancel, &addrs);
        assert_eq!(
            IblTransitionHook::decide(&hooks, &ibl_point()).unwrap(),
            TransitionDecision::Builtin
        );
        assert!(
            WallLawHook::shear_coefficient(&hooks, &wall_point())
                .unwrap()
                .coefficient
                .is_none()
        );
        let span = StationIncidencePoint {
            alpha_deg: 4.0,
            mach: 0.1,
            span_m: 6.0,
            n_span: 3,
            station_y_m: &[0.0, 1.5, 3.0],
            station_chord_m: &[1.0, 0.8, 0.6],
            base_increment_rad: &[0.0, 0.0, 0.0],
        };
        assert_eq!(
            StationIncidenceHook::increment_rad(&hooks, &span).unwrap(),
            vec![0.0, 0.0, 0.0]
        );
    }
}
