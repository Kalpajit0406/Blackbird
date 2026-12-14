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
//!   there is no jet propwash solver. A second propeller engine is NOT
//!   solved: the result names the engine used and lists the rest in
//!   `unmodelled_propeller_engines`, and preflight warns about them,
//!   so a twin is never read as a single's answer.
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
    #[error(
        "mean aerodynamic chord {0} m is not a positive, finite length, so the freestream \
         Re*nu/MAC has no physical value; fix the wing root/tip chord in the assembly"
    )]
    BadMeanChord(f64),
}

/// Mean aerodynamic chord (MAC) of the assembly's first wing, or `None`
/// when the assembly has no wing.
///
/// For a straight tapered wing with root chord `c_r` and taper ratio
/// `lambda = c_t / c_r` the spanwise MAC is
/// `(2/3) * c_r * (1 + lambda + lambda^2) / (1 + lambda)`.
/// This is the reference length for a Reynolds number. It is NOT the
/// mean geometric chord `(c_r + c_t) / 2`, which is what an earlier
/// version of this function returned and mislabelled as the MAC.
pub fn assembly_mean_chord_m(assembly: &AircraftAssembly) -> Option<f64> {
    let wing = assembly.first_wing()?;
    if let ComponentParams::Wing {
        root_chord_m,
        tip_chord_m,
        ..
    } = &wing.params
    {
        Some(mean_aerodynamic_chord_m(*root_chord_m, *tip_chord_m))
    } else {
        None
    }
}

/// Spanwise mean aerodynamic chord of a straight tapered wing. A
/// non-positive root chord or a negative tip chord is not a wing
/// section, so the caller's own component validation is expected to
/// have rejected it already; this function stays total and returns
/// the root chord in that impossible case.
pub fn mean_aerodynamic_chord_m(root_chord_m: f64, tip_chord_m: f64) -> f64 {
    let usable = root_chord_m.is_finite()
        && root_chord_m > 0.0
        && tip_chord_m.is_finite()
        && tip_chord_m >= 0.0;
    if !usable {
        return root_chord_m;
    }
    let lambda = tip_chord_m / root_chord_m;
    (2.0 / 3.0) * root_chord_m * (1.0 + lambda + lambda * lambda) / (1.0 + lambda)
}

/// Freestream speed implied by a scene for an assembly run:
/// `V = Re * nu / MAC`, with the Reynolds number from the scene
/// operating point, the kinematic viscosity from the atmosphere, and
/// the wing mean aerodynamic chord as the reference length. The
/// assembly carries no freestream speed of its own, and the scene
/// carries no freestream field, so this is the one honest derivation
/// from the numbers that exist.
///
/// The MAC is the denominator: a zero or non-positive chord used to give an
/// infinite freestream that then failed later as an implausible propeller
/// inflow, naming the wrong field. It is refused here by name.
pub fn assembly_freestream_m_s(
    reynolds_number: f64,
    kinematic_viscosity_m2_s: f64,
    mean_chord_m: f64,
) -> Result<f64, AircraftSolverError> {
    if !(mean_chord_m.is_finite() && mean_chord_m > 0.0) {
        return Err(AircraftSolverError::BadMeanChord(mean_chord_m));
    }
    if !(reynolds_number.is_finite() && reynolds_number > 0.0) {
        return Err(AircraftSolverError::BadMeanChord(mean_chord_m));
    }
    Ok(reynolds_number * kinematic_viscosity_m2_s / mean_chord_m)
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

/// The sweep and dihedral the assembly's wing states, degrees.
///
/// `None` when the assembly has no wing. The angles are the assembly's own
/// numbers, not a default: an assembly that states a 10 degree sweep is a swept
/// wing, and both the lattice and the viewer must use that number.
pub fn assembly_wing_angles(assembly: &AircraftAssembly) -> Option<(f64, f64)> {
    let wing = assembly.first_wing()?;
    match &wing.params {
        ComponentParams::Wing {
            sweep_deg,
            dihedral_deg,
            ..
        } => Some((*sweep_deg, *dihedral_deg)),
        _ => None,
    }
}

/// The lattice stations an assembly's wing describes, or `None` when it is
/// unswept and flat.
///
/// `aircraft_to_vlm_config` carries a span and two chords, which is a flat
/// sheet. The assembly may also state a sweep and a dihedral; those were parsed,
/// built into the CAD body and drawn swept, while the solve stayed flat. This is
/// the bridge: the same numbers the display draws become the station list the
/// lattice integrates.
pub fn aircraft_wing_stations(
    assembly: &AircraftAssembly,
) -> Option<Vec<crate::vlm::VlmStation>> {
    let wing = assembly.first_wing()?;
    let (span_m, root_chord_m, tip_chord_m, sweep_deg, dihedral_deg) = match &wing.params {
        ComponentParams::Wing {
            span_m,
            root_chord_m,
            tip_chord_m,
            sweep_deg,
            dihedral_deg,
            ..
        } => (*span_m, *root_chord_m, *tip_chord_m, *sweep_deg, *dihedral_deg),
        _ => return None,
    };
    if sweep_deg == 0.0 && dihedral_deg == 0.0 {
        return None;
    }
    Some(crate::vlm::stations_from_planform(
        span_m,
        root_chord_m,
        tip_chord_m,
        sweep_deg,
        dihedral_deg,
    ))
}

/// Builds the propeller config from the assembly's FIRST engine
/// component. Freestream speed and density come from the scene
/// operating point + atmosphere at run time (see
/// `assembly_freestream_m_s`); the propeller's spanwise centre is
/// `position[1]` of the declared housing centre (aircraft coords,
/// origin at the wing root quarter-chord — see
/// `ComponentParams::Engine::position`). The housing centre's
/// x/z are placement only: the slipstream model has no axial or
/// vertical offset, so neither is read here. Errors when there is no engine, when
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

/// Names of the assembly's propeller engines, in component order.
///
/// Propwash solves only the first one (`aircraft_to_propeller_config`),
/// so every name after the first is an engine a run leaves unmodelled.
/// Jet engines are not listed: they carry no propeller and propwash
/// refuses a first engine that is a jet outright.
pub fn propeller_engine_names(assembly: &AircraftAssembly) -> Vec<String> {
    assembly
        .components
        .iter()
        .filter_map(|c| match &c.params {
            ComponentParams::Engine {
                engine_kind: EngineKind::Propeller,
                ..
            } => Some(c.name.clone()),
            _ => None,
        })
        .collect()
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
                        sweep_deg: 0.0,
                        dihedral_deg: 0.0,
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
        let res = solve_propwash_vlm(&prop, &wing).expect("trainer propwash");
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
        let v = assembly_freestream_m_s(1_000_000.0, 1.4607e-5, 1.25).expect("MAC is a length");
        assert!((v - 11.6856).abs() < 1e-3, "V = {v}");
        // A zero MAC is a division by nothing: it used to return an infinite
        // freestream that surfaced later as an implausible propeller inflow,
        // naming the wrong field.
        for bad in [0.0_f64, -0.5, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    assembly_freestream_m_s(1_000_000.0, 1.4607e-5, bad),
                    Err(AircraftSolverError::BadMeanChord(_))
                ),
                "MAC {bad} must be refused by name"
            );
        }
        // Trainer wing: root 1.5 m, tip 1.0 m, so lambda = 2/3 and the
        // spanwise MAC is (2/3)*1.5*(1 + 2/3 + 4/9)/(5/3) = 1.266667 m.
        // The mean geometric chord, (1.5+1.0)/2 = 1.25 m, is a different
        // number and is not the Reynolds reference length.
        let assembly = trainer_assembly();
        let mac = assembly_mean_chord_m(&assembly).expect("trainer has a wing");
        assert!((mac - 1.266_666_666_666_666_7).abs() < 1e-12, "MAC = {mac}");
        assert!((mac - 1.25).abs() > 1e-3, "MAC must differ from the geometric mean");
    }

    #[test]
    fn mean_aerodynamic_chord_matches_the_tapered_wing_integral() {
        // MAC is defined as (1/S) * integral c(y)^2 dy over the semispan.
        // Integrating the linear taper numerically must agree with the
        // closed form, which is the only way to trust the constant.
        for &(root, tip) in &[(1.0_f64, 1.0_f64), (1.5, 1.0), (1.0, 0.4), (2.0, 0.0)] {
            let b = 10.0_f64;
            let c = |eta: f64| root + (tip - root) * eta;
            let n = 200_000usize;
            let (mut area, mut chord_sq) = (0.0, 0.0);
            for i in 0..n {
                let eta = (i as f64 + 0.5) / n as f64;
                let dy = b * 0.5 / n as f64;
                area += c(eta) * dy;
                chord_sq += c(eta) * c(eta) * dy;
            }
            let integral = chord_sq / area;
            let closed = mean_aerodynamic_chord_m(root, tip);
            assert!(
                (closed - integral).abs() < 1e-4 * integral.max(1e-6),
                "root {root} tip {tip}: closed form {closed:.9} vs integral {integral:.9}"
            );
        }
        // A rectangular wing has MAC = chord; a point tip has MAC = 2/3 root.
        assert!((mean_aerodynamic_chord_m(1.2, 1.2) - 1.2).abs() < 1e-12);
        assert!((mean_aerodynamic_chord_m(1.2, 0.0) - 0.8).abs() < 1e-12);
    }
}
