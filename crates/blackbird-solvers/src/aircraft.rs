//! Aircraft assembly -> solver configs (F10).
//!
//! The assembly is the named parametric aircraft from
//! `blackbird-core::aircraft`. These converters are the only place
//! that maps assembly components onto solver inputs:
//! - the FIRST wing component becomes the VLM wing (`n_span` from its
//!   `span_stations`, `n_chord` fixed at 4 — the panel count the VLM
//!   gates were measured with);
//! - the FIRST engine component becomes the propeller config, and it
//!   must be a propeller engine: jet thrust is recorded data only,
//!   there is no jet propwash solver.
//!
//! Precedence (documented in `scene_run`): when a scene carries an
//! aircraft, the assembly wins over the inline `wing`/`propeller`
//! config in the solver choice; the inline config is the fallback
//! when there is no aircraft.

use blackbird_core::{AircraftAssembly, ComponentParams, EngineKind};
use thiserror::Error;

use crate::propulsion::PropellerConfig;
use crate::vlm::VlmWingConfig;

#[derive(Debug, Error)]
pub enum AircraftSolverError {
    #[error("assembly '{assembly}' has no wing component: vlm needs a wing component")]
    NoWing { assembly: String },
    #[error("assembly '{assembly}' has no engine component: propwash needs a propeller engine")]
    NoEngine { assembly: String },
    #[error("propwash needs a propeller engine: engine '{engine}' in assembly '{assembly}' is a jet (jet thrust is recorded data only; there is no jet propwash solver)")]
    JetEngine { assembly: String, engine: String },
    #[error("propeller engine '{engine}' in assembly '{assembly}' has no propeller numbers")]
    MissingPropellerNumbers { assembly: String, engine: String },
}

/// Mean aerodynamic chord of the assembly's first wing
/// (`S / span` = `0.5 * (root + tip)` for the straight tapered wing),
/// or `None` when the assembly has no wing. Used to derive the
/// freestream speed from the scene Reynolds number (see
/// `assembly_freestream_m_s`).
pub fn assembly_mean_chord_m(assembly: &AircraftAssembly) -> Option<f64> {
    let wing = assembly.first_wing()?;
    if let ComponentParams::Wing {
        root_chord_m,
        tip_chord_m,
        ..
    } = &wing.params
    {
        Some(0.5 * (root_chord_m + tip_chord_m))
    } else {
        None
    }
}

/// Freestream speed implied by a scene for an assembly run:
/// `V = Re * nu / MAC`, with the Reynolds number from the scene
/// operating point, the kinematic viscosity from the atmosphere, and
/// the wing mean aerodynamic chord as the reference length. The
/// assembly carries no freestream speed of its own, and the scene
/// carries no freestream field, so this is the one honest derivation
/// from the numbers that exist.
pub fn assembly_freestream_m_s(
    reynolds_number: f64,
    kinematic_viscosity_m2_s: f64,
    mean_chord_m: f64,
) -> f64 {
    reynolds_number * kinematic_viscosity_m2_s / mean_chord_m
}

/// Builds the VLM wing config from the assembly's FIRST wing
/// component. Alpha and Mach come from the scene operating point.
/// Errors when the assembly has no wing.
pub fn aircraft_to_vlm_config(
    assembly: &AircraftAssembly,
    alpha_deg: f64,
    mach: f64,
) -> Result<VlmWingConfig, AircraftSolverError> {
    let wing = assembly.first_wing().ok_or_else(|| {
        AircraftSolverError::NoWing {
            assembly: assembly.name.clone(),
        }
    })?;
    let (span_m, root_chord_m, tip_chord_m, span_stations) =
        match &wing.params {
            ComponentParams::Wing {
                span_m,
                root_chord_m,
                tip_chord_m,
                span_stations,
                ..
            } => (*span_m, *root_chord_m, *tip_chord_m, *span_stations),
            _ => {
                return Err(AircraftSolverError::NoWing {
                    assembly: assembly.name.clone(),
                });
            }
        };
    Ok(VlmWingConfig {
        span_m,
        root_chord_m,
        tip_chord_m,
        n_span: span_stations,
        n_chord: 4,
        alpha_deg,
        mach,
        ground_height_m: None,
    })
}

/// Builds the propeller config from the assembly's FIRST engine
/// component. Freestream speed and density come from the scene
/// operating point + atmosphere at run time (see
/// `assembly_freestream_m_s`); the propeller's spanwise centre is
/// the engine's y position. Errors when there is no engine, when
/// the first engine is a jet, or when a propeller engine carries no
/// propeller numbers.
pub fn aircraft_to_propeller_config(
    assembly: &AircraftAssembly,
    freestream_m_s: f64,
    rho_kg_m3: f64,
) -> Result<PropellerConfig, AircraftSolverError> {
    let engine = assembly.first_engine().ok_or_else(|| {
        AircraftSolverError::NoEngine {
            assembly: assembly.name.clone(),
        }
    })?;
    let (engine_kind, position, propeller) = match &engine.params {
        ComponentParams::Engine {
            engine_kind,
            position,
            propeller,
            ..
        } => (*engine_kind, *position, *propeller),
        _ => {
            return Err(AircraftSolverError::NoEngine {
                assembly: assembly.name.clone(),
            });
        }
    };
    match engine_kind {
        EngineKind::Jet => Err(AircraftSolverError::JetEngine {
            assembly: assembly.name.clone(),
            engine: engine.name.clone(),
        }),
        EngineKind::Propeller => {
            let prop = propeller.ok_or_else(|| {
                AircraftSolverError::MissingPropellerNumbers {
                    assembly: assembly.name.clone(),
                    engine: engine.name.clone(),
                }
            })?;
            Ok(PropellerConfig {
                radius_m: prop.radius_m,
                hub_radius_m: prop.hub_radius_m,
                num_blades: prop.num_blades,
                rpm: prop.rpm,
                pitch_deg_at_75pct: prop.pitch_deg_at_75pct,
                chord_m: prop.chord_m,
                freestream_m_s,
                rho_kg_m3,
                y_center_m: position[1],
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::propulsion::solve_propwash_vlm;
    use crate::vlm::solve_vlm_wing;
    use blackbird_core::{
        AircraftComponent, ComponentKind, JetNumbers, NacelleNumbers, PropellerNumbers,
    };

    fn trainer_assembly() -> AircraftAssembly {
        AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![
                AircraftComponent {
                    name: "main_wing".to_string(),
                    kind: ComponentKind::Wing,
                    material: Some("Al 7075-T6".to_string()),
                    params: ComponentParams::Wing {
                        span_m: 10.0,
                        root_chord_m: 1.5,
                        tip_chord_m: 1.0,
                        thickness_ratio: 0.12,
                        span_stations: 9,
                        chord_points: 24,
                    },
                },
                AircraftComponent {
                    name: "engine_left".to_string(),
                    kind: ComponentKind::Engine,
                    material: Some("Ti-6Al-4V".to_string()),
                    params: ComponentParams::Engine {
                        engine_kind: EngineKind::Propeller,
                        housing: NacelleNumbers {
                            length_m: 2.0,
                            outer_radius_m: 0.6,
                            inner_radius_m: 0.45,
                            axial_stations: 6,
                            radial_points: 24,
                        },
                        position: [0.5, -2.5, 0.0],
                        propeller: Some(PropellerNumbers {
                            radius_m: 0.45,
                            hub_radius_m: 0.08,
                            num_blades: 2,
                            rpm: 4500.0,
                            pitch_deg_at_75pct: 22.0,
                            chord_m: 0.06,
                        }),
                        jet: None,
                    },
                },
            ],
        }
    }

    fn jet_assembly() -> AircraftAssembly {
        let mut assembly = trainer_assembly();
        assembly.components[1] = AircraftComponent {
            name: "engine_left".to_string(),
            kind: ComponentKind::Engine,
            material: None,
            params: ComponentParams::Engine {
                engine_kind: EngineKind::Jet,
                housing: NacelleNumbers {
                    length_m: 2.0,
                    outer_radius_m: 0.6,
                    inner_radius_m: 0.45,
                    axial_stations: 6,
                    radial_points: 24,
                },
                position: [0.5, -2.5, 0.0],
                propeller: None,
                jet: Some(JetNumbers {
                    thrust_n: 5000.0,
                    exhaust_velocity_m_s: 300.0,
                }),
            },
        };
        assembly
    }

    #[test]
    fn assembly_vlm_matches_inline_wing_exactly() {
        // Same solver, same inputs, must be identical: the assembly
        // wing (span 10, root 1.5, tip 1.0, 9 span stations) maps to
        // the inline VlmWingConfig with n_span 9, n_chord 4.
        let assembly = trainer_assembly();
        let from_assembly =
            aircraft_to_vlm_config(&assembly, 5.0, 0.0).unwrap();
        let inline = VlmWingConfig {
            span_m: 10.0,
            root_chord_m: 1.5,
            tip_chord_m: 1.0,
            n_span: 9,
            n_chord: 4,
            alpha_deg: 5.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let res_a = solve_vlm_wing(&from_assembly).unwrap();
        let res_b = solve_vlm_wing(&inline).unwrap();
        assert!((res_a.cl - res_b.cl).abs() < 1e-9, "cl {} vs {}", res_a.cl, res_b.cl);
        assert!((res_a.cdi - res_b.cdi).abs() < 1e-9, "cdi {} vs {}", res_a.cdi, res_b.cdi);
        assert!((res_a.cm_le - res_b.cm_le).abs() < 1e-9);
    }

    #[test]
    fn assembly_propwash_runs() {
        let assembly = trainer_assembly();
        let wing = aircraft_to_vlm_config(&assembly, 5.0, 0.0).unwrap();
        let prop = aircraft_to_propeller_config(&assembly, 25.0, 1.225).unwrap();
        assert!((prop.y_center_m - (-2.5)).abs() < 1e-12);
        let res = solve_propwash_vlm(&prop, &wing);
        assert!(res.bemt.thrust_n > 0.0, "thrust {}", res.bemt.thrust_n);
        assert!(res.propwash_cl > res.clean_cl);
    }

    #[test]
    fn jet_engine_propwash_errors_clearly() {
        let assembly = jet_assembly();
        let err = aircraft_to_propeller_config(&assembly, 25.0, 1.225).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("propwash needs a propeller engine"),
            "error was: {message}"
        );
        assert!(message.contains("engine_left"), "error was: {message}");
    }

    #[test]
    fn wingless_assembly_errors_on_vlm_config() {
        let mut assembly = trainer_assembly();
        assembly.components.retain(|c| c.kind != ComponentKind::Wing);
        let err = aircraft_to_vlm_config(&assembly, 5.0, 0.0).unwrap_err();
        assert!(
            matches!(err, AircraftSolverError::NoWing { .. }),
            "error was: {err}"
        );
    }

    #[test]
    fn freestream_derivation_is_re_times_nu_over_mac() {
        // Trainer at Re 1e6, sea-level nu, MAC 1.25 m.
        let v = assembly_freestream_m_s(1_000_000.0, 1.4607e-5, 1.25);
        assert!((v - 11.6856).abs() < 1e-3, "V = {v}");
        let assembly = trainer_assembly();
        assert!((assembly_mean_chord_m(&assembly).unwrap() - 1.25).abs() < 1e-12);
    }
}
