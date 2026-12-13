//! Pre-flight checker for a parsed scene.

use serde::{Deserialize, Serialize};

use crate::aircraft::ComponentKind;
use crate::named_selection::{selection_target_problem, SelectionTarget};
use crate::scene::{AirfoilSource, CaseScene, SolverChoice, ATTACHED_FLOW_BAND_DEG};

/// Highest Mach the 2D panel solver will evaluate.
///
/// Mirrors `blackbird_solvers::panel_2d::MAX_KT_MACH` (core cannot depend on
/// solvers, so the value is repeated here). The solver still refuses above it,
/// so the two can never drift into a silent clamp: this constant only moves the
/// refusal earlier, into `scene validate`.
pub const PANEL_MACH_LIMIT: f64 = 0.85;

/// Highest Mach the vortex lattice solver accepts, mirroring
/// `blackbird_solvers::vlm::VLM_PG_MACH_LIMIT` (this crate cannot depend on the
/// solver crate, so the value is repeated here). The solver still refuses above
/// it (`VlmError::MachOutOfRange`); this constant only moves the refusal into
/// `scene validate`, so a validated scene cannot fail later inside the solve.
pub const VLM_MACH_LIMIT: f64 = 0.70;

/// Sweep band the station lattice can integrate, degrees.
///
/// Mirrors `blackbird_solvers::vlm::VLM_SWEEP_BAND_DEG` (the solver refuses the
/// same band, so `scene validate` and `run` agree). The force loop projects each
/// bound vortex onto the span and takes its downwash in a straight-aft Trefftz
/// plane; a wing swept much past this is a geometry that projection no longer
/// describes.
pub const WING_SWEEP_BAND_DEG: (f64, f64) = (-45.0, 45.0);

/// Dihedral band the station lattice is built for, degrees.
///
/// Mirrors `blackbird_solvers::vlm::VLM_DIHEDRAL_BAND_DEG`. The lattice places
/// the tip at `z = (b/2)*tan(dihedral)` but keeps lift vertical, so the sideways
/// component a real dihedral produces is not modelled.
pub const WING_DIHEDRAL_BAND_DEG: (f64, f64) = (-20.0, 20.0);

/// A single pre-flight issue, with a machine-readable code and a message naming the fix.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PreflightIssue {
    /// Machine-readable code, e.g. `missing_airfoil`.
    pub code: String,
    /// Human-readable message naming the fix.
    pub message: String,
}

/// Result of running the pre-flight checker on a scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PreflightReport {
    /// Issues that stop the run; each message names the fix.
    pub blockers: Vec<PreflightIssue>,
    /// Issues that do not block the run.
    pub warnings: Vec<PreflightIssue>,
    /// Plain-words summary of the scene.
    pub summary: String,
    /// True when `blockers` is empty.
    pub ok: bool,
}

/// A wing planform the named solver will not integrate.
///
/// `solver_name` is the solver the case chose, because the same planform is
/// admissible for `vlm` (station lattice) and not for `propwash` (flat sheet
/// only). Every message names the field and the fix.
fn check_wing_planform(
    solver_name: &str,
    sweep_deg: f64,
    dihedral_deg: f64,
    blockers: &mut Vec<PreflightIssue>,
) {
    for (field, value, band) in [
        ("sweep_deg", sweep_deg, WING_SWEEP_BAND_DEG),
        ("dihedral_deg", dihedral_deg, WING_DIHEDRAL_BAND_DEG),
    ] {
        if !value.is_finite() {
            blockers.push(PreflightIssue {
                code: format!("bad_wing_{field}"),
                message: format!(
                    "solver.{solver_name}.wing.{field} is not a finite angle; set it to a \
                     number inside {}..{} degrees, or leave it out",
                    band.0, band.1
                ),
            });
        } else if !(band.0..=band.1).contains(&value) {
            blockers.push(PreflightIssue {
                code: format!("wing_{field}_outside_band"),
                message: format!(
                    "solver.{solver_name}.wing.{field} is {value} degrees, outside the \
                     {}..{} degree band this lattice can integrate; set it inside the band \
                     or leave it out for a straight wing",
                    band.0, band.1
                ),
            });
        }
    }
}

/// Probe lattice preflight evaluates the orographic field on.
///
/// The solver samples one point per span station, so a 16x16 lattice over the
/// whole ground is already finer than any span line through it. It is a cap on
/// work, not a physics constant: the count actually used is reported.
const OROGRAPHIC_PEAK_PROBES: usize = 256;

/// Peak orographic upwash a hill field presents at a stated height, degrees.
///
/// The height-decayed slope is the general Poisson solution, not one scalar
/// factor: `Terrain::analytic` sums ripples of different wavelengths, and each
/// decays as `exp(-|k| z)` with its own `|k|`. So this asks the field itself -
/// [`crate::ground::Terrain::peak_orographic_incidence_rad`], the same method the
/// VLM evaluates per station - and cannot disagree with the solve about a scene
/// it is warning about. It used to take the analytic peak slope `2*pi*A/L` and
/// multiply by `exp(-2*pi*z/L)`, which is the one-ripple answer.
fn orographic_peak_deg(terrain: &crate::ground::Terrain, height_m: f64) -> f64 {
    terrain
        .peak_orographic_incidence_rad(height_m, OROGRAPHIC_PEAK_PROBES)
        .0
        .to_degrees()
}

/// Inspect a parsed scene and report blockers, warnings, and a plain-words summary.
pub fn preflight(scene: &CaseScene) -> PreflightReport {
    let mut blockers = Vec::new();
    let mut warnings = Vec::new();

    if scene.solver.is_panel_2d() && scene.airfoil.is_none() {
        blockers.push(PreflightIssue {
            code: "missing_airfoil".to_string(),
            message: "panel_2d needs an airfoil: add airfoil {\"kind\": \"naca4\", \"code\": \"0012\"} to the scene".to_string(),
        });
    }

    // A vlm/propwash scene that carries an aircraft assembly takes its
    // wing from the assembly; without a wing component there is nothing
    // to solve.
    if matches!(
        scene.solver,
        SolverChoice::Vlm { .. } | SolverChoice::Propwash { .. }
    ) {
        if let Some(aircraft) = &scene.aircraft {
            if !aircraft
                .components
                .iter()
                .any(|c| c.kind == ComponentKind::Wing)
            {
                blockers.push(PreflightIssue {
                    code: "missing_assembly_wing".to_string(),
                    message: format!(
                        "{} with aircraft '{}' needs a wing component: add a component {{\"name\": \"main_wing\", \"kind\": \"wing\", \"params\": {{\"kind\": \"wing\", ...}}}} to aircraft.components",
                        scene.solver.name(),
                        aircraft.name
                    ),
                });
            }
        }
    }

    for sel in &scene.named_selections {
        if let Some((code, message)) = selection_target_problem(scene, sel) {
            blockers.push(PreflightIssue { code, message });
        }
    }

    let mut selection_names: Vec<&str> = scene
        .named_selections
        .iter()
        .map(|sel| sel.name.as_str())
        .collect();
    selection_names.sort_unstable();
    let mut duplicated_selection_names: Vec<&str> = Vec::new();
    for pair in selection_names.windows(2) {
        if pair[0] == pair[1] && !duplicated_selection_names.contains(&pair[0]) {
            duplicated_selection_names.push(pair[0]);
        }
    }
    for name in duplicated_selection_names {
        blockers.push(PreflightIssue {
            code: "duplicate_selection_name".to_string(),
            message: format!(
                "named selection '{name}' is declared more than once: rename one of the selections so every name is unique"
            ),
        });
    }

    for assignment in &scene.material_assignments {
        if !scene
            .named_selections
            .iter()
            .any(|sel| sel.name == assignment.selection)
        {
            blockers.push(PreflightIssue {
                code: "assignment_unknown_selection".to_string(),
                message: format!(
                    "material assignment references selection '{}', which does not exist in this scene: add a named selection '{}', or fix the assignment to name an existing selection",
                    assignment.selection, assignment.selection
                ),
            });
        }
    }

    for (i, a) in scene.material_assignments.iter().enumerate() {
        let Some(a_selection) = scene
            .named_selections
            .iter()
            .find(|sel| sel.name == a.selection)
        else {
            continue;
        };
        let SelectionTarget::AircraftComponent {
            component: a_component,
        } = &a_selection.target
        else {
            continue;
        };
        for b in scene.material_assignments.iter().skip(i + 1) {
            if a.material == b.material {
                continue;
            }
            let Some(b_selection) = scene
                .named_selections
                .iter()
                .find(|sel| sel.name == b.selection)
            else {
                continue;
            };
            let SelectionTarget::AircraftComponent {
                component: b_component,
            } = &b_selection.target
            else {
                continue;
            };
            if a_component != b_component {
                continue;
            }
            blockers.push(PreflightIssue {
                code: "assignment_conflict".to_string(),
                message: format!(
                    "material assignments '{}' (material '{}') and '{}' (material '{}') both select aircraft component '{}' with different materials: give the component one material, or retarget one of the selections",
                    a.selection, a.material, b.selection, b.material, a_component
                ),
            });
        }
    }

    let op = &scene.operating_point;

    if !op.reynolds_number.is_finite() || op.reynolds_number <= 0.0 {
        blockers.push(PreflightIssue {
            code: "bad_reynolds".to_string(),
            message: "Reynolds number must be a positive finite value: set operating_point.reynolds_number to a positive finite value".to_string(),
        });
    }

    if !op.mach.is_finite() || op.mach < 0.0 || op.mach >= 1.0 {
        blockers.push(PreflightIssue {
            code: "bad_mach".to_string(),
            message: "Mach must satisfy 0 <= Mach < 1: the subsonic panel method needs 0 <= Mach < 1, set operating_point.mach accordingly".to_string(),
        });
    } else if scene.solver.is_panel_2d() && op.mach > PANEL_MACH_LIMIT {
        // The 2D panel method's Karman-Tsien correction is refused above this
        // Mach (`panel_2d::MAX_KT_MACH`, same value). This blocker catches it
        // before a solve so `scene validate` and `run` agree, rather than a
        // validated scene failing later inside the solver.
        blockers.push(PreflightIssue {
            code: "mach_above_panel_limit".to_string(),
            message: format!(
                "the 2D panel method refuses Mach above {PANEL_MACH_LIMIT} because its \
                 small-disturbance correction is not valid there and there is no shock model; \
                 set operating_point.mach to {PANEL_MACH_LIMIT} or below, or choose the vlm \
                 solver for a higher-Mach wing"
            ),
        });
    } else if scene.solver.is_vlm_wing() && op.mach > VLM_MACH_LIMIT {
        // `vlm::solve_vlm_wing` refuses above this Mach instead of clamping
        // (`mach.clamp(0.0, 0.7)` used to answer a Mach 0.95 request with a
        // Mach 0.7 result). Refusing here means `scene validate` and `run`
        // agree on the same scene.
        blockers.push(PreflightIssue {
            code: "mach_above_vlm_limit".to_string(),
            message: format!(
                "the vortex lattice method refuses Mach above {VLM_MACH_LIMIT} because its \
                 Prandtl-Glauert correction is not valid there; set operating_point.mach to \
                 {VLM_MACH_LIMIT} or below, or use the viscous VLM path \
                 (`solve_vlm_viscous_wing`, valid to 0.88) which is not reachable from a scene"
            ),
        });
    }

    if !op.n_crit.is_finite() || op.n_crit <= 0.0 {
        blockers.push(PreflightIssue {
            code: "bad_ncrit".to_string(),
            message: "Ncrit must be a positive finite value: set operating_point.n_crit to a positive Ncrit (default 9)".to_string(),
        });
    }

    if !op.angle_of_attack_deg.is_finite() {
        blockers.push(PreflightIssue {
            code: "bad_alpha".to_string(),
            message: "Angle of attack must be finite: set operating_point.angle_of_attack_deg to a finite angle of attack".to_string(),
        });
    }

    // Sweep and dihedral are lattice geometry, not display angles. `vlm` solves
    // them on its station lattice; `propwash` wraps the flat sheet, which has no
    // station list, so a swept wing there would be solved unswept while the case
    // said otherwise.
    match &scene.solver {
        SolverChoice::Vlm { wing } => {
            check_wing_planform("vlm", wing.sweep_deg, wing.dihedral_deg, &mut blockers);
        }
        SolverChoice::Propwash { wing, .. }
            if wing.sweep_deg != 0.0 || wing.dihedral_deg != 0.0 =>
        {
            blockers.push(PreflightIssue {
                code: "propwash_wing_planform".to_string(),
                message: format!(
                    "the propwash solver wraps an unswept, flat lattice and cannot consume \
                     solver.propwash.wing.sweep_deg {} or dihedral_deg {}: remove them, or \
                     use the vlm solver, which solves a station list",
                    wing.sweep_deg, wing.dihedral_deg
                ),
            });
        }
        _ => {}
    }

    // An unsteady case that asks for turbulence must say where it flies.
    // The Dryden scale length is `Lw = h` and the RMS gust is `0.1 x` the 20 ft
    // wind, so the altitude and the wind *are* the gust. The solver used to type
    // `60.0` m and `4.0` m/s into its filter for every scene, which made a 10 m
    // case and a 300 m case the same turbulence and looked like physics.
    if let SolverChoice::Unsteady { unsteady } = &scene.solver {
        if unsteady.enable_gust {
            let mut missing: Vec<&str> = Vec::new();
            if unsteady.altitude_m.is_none() {
                missing.push("solver.unsteady.altitude_m");
            }
            if unsteady.wind_20ft_m_s.is_none() {
                missing.push("solver.unsteady.wind_20ft_m_s");
            }
            if !missing.is_empty() {
                blockers.push(PreflightIssue {
                    code: "unsteady_gust_missing_weather".to_string(),
                    message: format!(
                        "this unsteady case enables the Dryden gust but does not say where it \
                         flies: set {} (altitude in metres above ground, wind in m/s at 20 ft), \
                         or set solver.unsteady.enable_gust to false",
                        missing.join(" and ")
                    ),
                });
            }
            if let Some(h) = unsteady.altitude_m {
                if !h.is_finite() || h < 0.0 {
                    blockers.push(PreflightIssue {
                        code: "bad_unsteady_gust".to_string(),
                        message: format!(
                            "solver.unsteady.altitude_m is {h}: the Dryden scale length is \
                             Lw = h, so the altitude must be a finite value at or above 0 m"
                        ),
                    });
                }
            }
            if let Some(w) = unsteady.wind_20ft_m_s {
                if !w.is_finite() || w < 0.0 {
                    blockers.push(PreflightIssue {
                        code: "bad_unsteady_gust".to_string(),
                        message: format!(
                            "solver.unsteady.wind_20ft_m_s is {w}: the RMS gust is 0.1 times \
                             this, so the wind must be a finite value at or above 0 m/s"
                        ),
                    });
                }
            }
        }
    }

    // The air a case is solved in. A wind block that cannot build a field is a
    // blocker here so `scene validate` and `run` agree, and a solver that does
    // not read wind says so instead of returning the still-air answer under a
    // scene that claims weather.
    if let Some(spec) = scene.wind.as_ref() {
        match spec.validate() {
            Err(e) => blockers.push(PreflightIssue {
                code: "bad_wind".to_string(),
                message: format!(
                    "the case states a wind that cannot be built: {e}; fix the field the \
                     message names in `wind`, or remove `wind` to solve in still air"
                ),
            }),
            Ok(()) => {
                // Only the VLM path has a station list to put a per-station
                // incidence on. Propwash wraps the flat sheet, so it cannot take
                // one - claiming otherwise here would be the same silent
                // substitution this checker exists to prevent.
                if !matches!(scene.solver, SolverChoice::Vlm { .. }) {
                    warnings.push(PreflightIssue {
                        code: "wind_not_consumed".to_string(),
                        message: format!(
                            "the case states a wind, but solver '{}' does not read it: the run \
                             is the still-air answer. The solver that consumes wind is vlm \
                             (frozen gust as a per-station incidence; the mean wind's axial \
                             and lateral components and the sideslip are reported, not solved)",
                            scene.solver.name()
                        ),
                    });
                }
            }
        }
    }

    // The height the model flies at is read by the terrain upwash and by the
    // wind shear, so a height that is not a height stops the scene here.
    if let Some(h) = scene.flight_height_m {
        if !h.is_finite() || h < 0.0 {
            blockers.push(PreflightIssue {
                code: "bad_flight_height".to_string(),
                message: format!(
                    "flight_height_m {h} is not a non-negative number; it is the height above \
                     the ground the model flies at, and the orographic upwash decays with it. \
                     Set a height in metres, or remove the field"
                ),
            });
        }
    }

    // A ground description the contact model cannot build must stop the run
    // before any solve: the display would draw a plane and the contact case
    // would refuse later, so `scene validate` and `run` would disagree.
    // `TerrainSpec::to_terrain` is the single authority here (it delegates to
    // `Terrain::analytic`), so this block adds no second set of limits.
    if let Some(spec) = scene.terrain.as_ref() {
        match spec.to_terrain() {
            Err(e) => blockers.push(PreflightIssue {
                code: "bad_terrain".to_string(),
                message: format!(
                    "the case names a ground that cannot be built: {e}; fix the field the \
                     message names in `terrain`, or remove `terrain` to solve against a flat \
                     ground"
                ),
            }),
            // Two different facts, and they deserve two different codes.
            //
            // A solver that cannot see the ground at all returns the
            // flat-ground answer, and nothing else in the scene says so - that
            // is `terrain_not_consumed`. A solver that reads the slope gets a
            // real, different answer, so labelling it "not consumed" was wrong
            // even though the message then went on to describe the consumption.
            // That warning fired for every VLM scene over hills and read
            // "but solver 'vlm' the vortex lattice method reads...", a sentence
            // that contradicts its own code and its own grammar.
            Ok(terrain) if spec.hill_amplitude_m.abs() > 0.0 => match &scene.solver {
                SolverChoice::Vlm { .. } | SolverChoice::Propwash { .. } => {
                    // The upwash decays with height, so a hill case has to say how
                    // high it flies before a number exists at all. The solver
                    // refuses without a height; refusing here means
                    // `scene validate` says so instead of the run failing later.
                    match scene.flight_height_agl_m() {
                        Some(height_m) => {
                            let peak = orographic_peak_deg(&terrain, height_m);
                            warnings.push(PreflightIssue {
                                code: "terrain_partially_consumed".to_string(),
                                message: format!(
                                    "the case names a terrain with {:.3} m hills; solver '{}' reads \
                                     its slope as a per-station upwash at the quarter chord, and at \
                                     the stated {height_m:.1} m height the steepest point of the \
                                     ground presents up to {peak:.2} deg (the span itself may see \
                                     less), but the ground surface itself is not solved and the \
                                     flow near it is not computed",
                                    spec.hill_amplitude_m,
                                    scene.solver.name()
                                ),
                            });
                        }
                        None => blockers.push(PreflightIssue {
                            code: "terrain_without_flight_height".to_string(),
                            message: format!(
                                "the case names {:.3} m hills with a {:.3} m wavelength but does \
                                 not say how high the wing flies, so the orographic upwash cannot \
                                 be computed: it decays as exp(-2*pi*z/L) with height z, and the \
                                 surface slope is the z = 0 limit, not the airspeed a flying wing \
                                 sees. Set solver.{}.wing.ground_height_m, or wind.flight_height_m",
                                spec.hill_amplitude_m,
                                spec.hill_wavelength_m,
                                scene.solver.name()
                            ),
                        }),
                    }
                }
                SolverChoice::Panel2d
                | SolverChoice::Unsteady { .. }
                | SolverChoice::Rans { .. }
                | SolverChoice::LbmPoiseuilleCpu { .. }
                | SolverChoice::GpuLbmBench { .. } => {
                    warnings.push(PreflightIssue {
                        code: "terrain_not_consumed".to_string(),
                        message: format!(
                            "the case names a terrain with {:.3} m hills, but solver '{}' does \
                             not read it: the run is the flat-ground answer; solvers that \
                             consume terrain: vlm and propwash (orographic upwash from the \
                             slope at each span station, decayed with height)",
                            spec.hill_amplitude_m,
                            scene.solver.name()
                        ),
                    });
                }
            },
            // Flat ground: the solve is the flat-ground solve, so there is
            // nothing to report.
            Ok(_) => {}
        }
    }

    // An attached-flow method cannot answer past its band, and the scene
    // already knows two of the three things that decide whether it will be
    // asked to. The lattice is still run - the numbers are the correct solution
    // of the linear problem - but a case that states 8 m/s of turbulence, or
    // hills steep enough to bend the flow, is warned here rather than
    // discovering it in the results with `attached_flow: false` and no reason.
    if matches!(scene.solver, SolverChoice::Vlm { .. })
        && op.angle_of_attack_deg.is_finite()
    {
        let alpha = op.angle_of_attack_deg.abs();
        // Terrain: the same decayed orographic peak the solver computes, at the
        // same height. An unstated height is a blocker above, so it contributes
        // nothing here rather than a number no solve would use.
        let terrain_peak_deg = match (scene.terrain.as_ref(), scene.flight_height_agl_m()) {
            (Some(t), Some(height_m))
                if t.hill_amplitude_m.abs() > 0.0 && t.hill_wavelength_m > 0.0 =>
            {
                match t.to_terrain() {
                    Ok(terrain) => orographic_peak_deg(&terrain, height_m),
                    // A ground that cannot be built is a blocker of its own above.
                    Err(_) => 0.0,
                }
            }
            _ => 0.0,
        };
        // Wind: the stochastic gust is bounded in practice by a few sigma, and
        // the stated amplitude of a discrete gust is exact. Take the turbulence
        // as `3 sigma_u / U` at the flight height - a 0.3% exceedance of a
        // Gaussian - because a single standard deviation would miss most of the
        // excursions a run will actually sample.
        let gust_peak_deg = scene
            .wind
            .as_ref()
            .filter(|w| w.turbulence_intensity > 0.0)
            .map(|w| {
                let sigma_w_over_u = w.turbulence_intensity * crate::scene::WIND_SIGMA_W_FRAC;
                (3.0 * sigma_w_over_u).atan().to_degrees()
            })
            .unwrap_or(0.0);
        let worst = alpha + terrain_peak_deg + gust_peak_deg;
        if worst > ATTACHED_FLOW_BAND_DEG {
            warnings.push(PreflightIssue {
                code: "incidence_past_attached_flow_band".to_string(),
                message: format!(
                    "angle of attack {:.2} deg plus up to {:.2} deg of terrain upwash and \
                     {:.2} deg of gust puts a station near {:.2} deg, past the \
                     {ATTACHED_FLOW_BAND_DEG} deg band where an attached-flow lattice describes \
                     a wing; the solve runs and its coefficients are the linear answer, but the \
                     headline's attached_flow will be false. Reduce the hill slope (amplitude \
                     per wavelength), the turbulence intensity, or the angle of attack",
                    op.angle_of_attack_deg, terrain_peak_deg, gust_peak_deg, worst
                ),
            });
        }
    }

    if op.angle_of_attack_deg.is_finite()
        && (op.angle_of_attack_deg < -5.0 || op.angle_of_attack_deg > 10.0)
    {
        let alpha_deg = op.angle_of_attack_deg;
        warnings.push(PreflightIssue {
            code: "alpha_outside_verified_band".to_string(),
            message: format!("angle of attack {alpha_deg} degrees is outside the -5 to 10 degree band the verify gates check; results carry the attached_flow flag past stall"),
        });
    }

    let airfoil_label = match &scene.airfoil {
        Some(AirfoilSource::Naca4 { code }) => format!("NACA {code}"),
        Some(AirfoilSource::UiucDat { path }) => path.clone(),
        None => "no airfoil".to_string(),
    };

    let alpha_deg = op.angle_of_attack_deg;
    let reynolds_number = op.reynolds_number;
    let mach = op.mach;
    let altitude_m = scene.atmosphere.geometric_altitude_m;
    let altitude_label = if altitude_m.abs() < f64::EPSILON {
        "sea level".to_string()
    } else {
        format!("{altitude_m} metres")
    };
    let summary = format!(
        "{airfoil_label} at {alpha_deg} degrees, Reynolds number {reynolds_number}, Mach {mach}, {altitude_label}"
    );

    let ok = blockers.is_empty();

    PreflightReport {
        blockers,
        warnings,
        summary,
        ok,
    }
}

#[cfg(test)]
mod tests {
    use super::{preflight, PANEL_MACH_LIMIT, VLM_MACH_LIMIT};
    use crate::scene::CaseScene;
    fn scene(airfoil_json: &str, alpha: f64, reynolds: f64, mach: f64, n_crit: f64) -> CaseScene {
        let json = format!(
            r#"{{"schema_version": "0.1.0", "case_name": "preflight-test", "airfoil": {airfoil_json}, "operating_point": {{"angle_of_attack_deg": {alpha}, "reynolds_number": {reynolds}, "mach": {mach}, "n_crit": {n_crit}}}, "atmosphere": {{"geometric_altitude_m": 0.0, "pressure_altitude_m": 0.0, "temperature_offset_k": 0.0}}, "solver": {{"kind": "panel2d"}}}}"#
        );
        CaseScene::from_json_str(&json).expect("valid scene JSON")
    }

    /// Same scene with a chosen solver block, for the per-solver Mach limits.
    fn scene_for(solver_json: &str, mach: f64) -> CaseScene {
        let json = format!(
            r#"{{"schema_version": "0.1.0", "case_name": "preflight-test", "operating_point": {{"angle_of_attack_deg": 2.0, "reynolds_number": 1000000.0, "mach": {mach}, "n_crit": 9.0}}, "atmosphere": {{"geometric_altitude_m": 0.0, "pressure_altitude_m": 0.0, "temperature_offset_k": 0.0}}, "solver": {solver_json}}}"#
        );
        CaseScene::from_json_str(&json).expect("valid scene JSON")
    }

    /// Sweep and dihedral are lattice geometry: a case may state them, and a
    /// case may not state one the lattice cannot integrate.
    #[test]
    fn a_wing_planform_is_admitted_inside_its_band_and_refused_outside() {
        let vlm = |wing: &str| {
            scene_for(
                &format!(r#"{{"kind":"vlm","wing":{{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":8,"n_chord":2{wing}}}}}"#),
                0.0,
            )
        };

        // A straight wing states nothing and is admitted.
        let straight = preflight(&vlm(""));
        assert!(straight.ok, "blockers: {:?}", straight.blockers);

        // A moderate sweep and dihedral are the geometry the station lattice
        // was built for.
        let swept = preflight(&vlm(r#","sweep_deg":30.0,"dihedral_deg":6.0"#));
        assert!(swept.ok, "blockers: {:?}", swept.blockers);

        // Past the band the force projection stops describing the wing.
        let too_swept = preflight(&vlm(r#","sweep_deg":70.0"#));
        assert!(!too_swept.ok);
        let msg = too_swept
            .blockers
            .iter()
            .find(|b| b.code == "wing_sweep_deg_outside_band")
            .map(|b| b.message.clone())
            .unwrap_or_default();
        assert!(
            msg.contains("70") && msg.contains("45"),
            "the refusal must name the value and the band: {msg}"
        );

        let too_raised = preflight(&vlm(r#","dihedral_deg":40.0"#));
        assert!(!too_raised.ok);
        assert!(too_raised
            .blockers
            .iter()
            .any(|b| b.code == "wing_dihedral_deg_outside_band"));

        // Propwash wraps the flat lattice, so it refuses any planform it cannot
        // consume, even one inside the vlm band.
        let propwash = scene_for(
            r#"{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":8,"n_chord":2,"sweep_deg":20.0},"propeller":{"radius_m":0.6,"hub_radius_m":0.1,"num_blades":3,"rpm":6000.0,"pitch_deg_at_75pct":20.0,"chord_m":0.06,"freestream_m_s":30.0,"rho_kg_m3":1.225,"y_center_m":0.0}}"#,
            0.0,
        );
        let report = preflight(&propwash);
        assert!(!report.ok, "a swept propwash wing passed preflight");
        assert!(
            report
                .blockers
                .iter()
                .any(|b| b.code == "propwash_wing_planform"),
            "{:?}",
            report.blockers
        );
    }

    /// An unsteady gust case must say where it flies.
    ///
    /// The solver typed `60.0` m and `4.0` m/s into its Dryden filter for every
    /// scene, so an unsteady case could ask for turbulence and get a house
    /// atmosphere without a word. The blocker names both fields and the way out.
    #[test]
    fn an_unsteady_gust_case_must_state_its_flight_condition() {
        let bare = scene_for(
            r#"{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":true}}"#,
            0.0,
        );
        let report = preflight(&bare);
        assert!(!report.ok, "a gust case with no weather passed");
        let codes: Vec<&str> = report.blockers.iter().map(|b| b.code.as_str()).collect();
        assert!(
            codes.contains(&"unsteady_gust_missing_weather"),
            "codes: {codes:?}"
        );
        let message = report
            .blockers
            .iter()
            .find(|b| b.code == "unsteady_gust_missing_weather")
            .map(|b| b.message.clone())
            .unwrap_or_default();
        assert!(
            message.contains("solver.unsteady.altitude_m")
                && message.contains("solver.unsteady.wind_20ft_m_s"),
            "the blocker must name both missing fields: {message}"
        );

        // Stated: admitted, and the numbers reach the solver.
        let stated = scene_for(
            r#"{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":true,"altitude_m":120.0,"wind_20ft_m_s":7.0}}"#,
            0.0,
        );
        let report = preflight(&stated);
        assert!(report.ok, "blockers: {:?}", report.blockers);

        // A value the filter cannot use is a different blocker, and it names the
        // value: an altitude below ground is not a flight condition.
        let bad = scene_for(
            r#"{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":true,"altitude_m":-5.0,"wind_20ft_m_s":7.0}}"#,
            0.0,
        );
        let report = preflight(&bad);
        assert!(!report.ok);
        assert!(report
            .blockers
            .iter()
            .any(|b| b.code == "bad_unsteady_gust" && b.message.contains("-5")));

        // A case with no gust needs no weather at all.
        let calm = scene_for(
            r#"{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":false}}"#,
            0.0,
        );
        let report = preflight(&calm);
        assert!(report.ok, "a gust-free case was blocked: {:?}", report.blockers);
    }

    /// A wind the solver cannot build stops the run; a wind the solver does not
    /// read is stated, not silently dropped.
    ///
    /// Both halves matter. Without the blocker, `scene validate` would pass a
    /// scene whose wind refuses to build and `run` would then silently fall back
    /// to still air (the consumer's `?` on a bad config), so the two commands
    /// would disagree. Without the warning, a panel scene carrying weather would
    /// return the still-air answer under a case that claims 8 m/s of sheared,
    /// turbulent air - and nothing in the picture or the report would say so.
    #[test]
    fn a_wind_the_solver_cannot_build_is_a_blocker_and_an_unread_one_warns() {
        let vlm_base = r#""schema_version":"0.1.0","case_name":"w",
            "operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},
            "solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,
            "tip_chord_m":1.0,"n_span":12,"n_chord":4}},"#;

        // VLM reads wind: a good block is admitted with no issue about wind.
        let good: CaseScene = serde_json::from_str(&format!(
            r#"{{{vlm_base}"wind":{{"mean_speed_m_s":8.0,"flight_height_m":10.0,
               "turbulence_intensity":0.1,"length_scale_m":100.0,"seed":3}}}}"#
        ))
        .unwrap();
        let report = preflight(&good);
        assert!(report.blockers.is_empty(), "blockers: {:?}", report.blockers);
        assert!(
            !report.warnings.iter().any(|w| w.code.starts_with("wind")),
            "a consumed wind must not warn: {:?}",
            report.warnings
        );

        // A negative length scale cannot build a filter: blocker naming the code.
        let bad: CaseScene = serde_json::from_str(&format!(
            r#"{{{vlm_base}"wind":{{"mean_speed_m_s":8.0,"flight_height_m":10.0,
               "length_scale_m":-5.0}}}}"#
        ))
        .unwrap();
        let report = preflight(&bad);
        let codes: Vec<&str> = report.blockers.iter().map(|b| b.code.as_str()).collect();
        assert!(
            codes.contains(&"bad_wind"),
            "expected bad_wind, got {codes:?}"
        );
        println!(
            "wind blocker: {}",
            report
                .blockers
                .iter()
                .find(|b| b.code == "bad_wind")
                .map(|b| b.message.as_str())
                .unwrap_or("")
        );

        // A panel scene cannot see wind, so it must say so.
        let panel: CaseScene = serde_json::from_str(
            r#"{"schema_version":"0.1.0","case_name":"p",
                "airfoil":{"kind":"naca4","code":"0012"},
                "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},
                "wind":{"mean_speed_m_s":8.0,"flight_height_m":0.0}}"#,
        )
        .unwrap();
        let report = preflight(&panel);
        assert!(
            report.warnings.iter().any(|w| w.code == "wind_not_consumed"),
            "a panel scene with weather must warn: {:?}",
            report.warnings
        );
        assert!(report.blockers.is_empty(), "it is a warning, not a blocker");

        // Propwash wraps the flat sheet and cannot take a per-station
        // incidence, so it must warn rather than be credited with a wind it
        // never reads. This is the half that keeps the checker honest about its
        // own solver list.
        let pw: CaseScene = serde_json::from_str(
            r#"{"schema_version":"0.1.0","case_name":"pw",
                "operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},
                "solver":{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,
                "tip_chord_m":1.0,"n_span":12,"n_chord":2},
                "propeller":{"radius_m":0.45,"hub_radius_m":0.08,"num_blades":2,
                "rpm":4500.0,"pitch_deg_at_75pct":22.0,"chord_m":0.06,"freestream_m_s":25.0,
                "rho_kg_m3":1.225,"y_center_m":0.0}},
                "wind":{"mean_speed_m_s":8.0,"flight_height_m":5.0}}"#,
        )
        .unwrap();
        let report = preflight(&pw);
        assert!(
            report.warnings.iter().any(|w| w.code == "wind_not_consumed"),
            "propwash has no station list, so it must warn: {:?}",
            report.warnings
        );
    }

    #[test]
    fn first_flight_template_is_ok() {
        let scene =
            CaseScene::first_flight_naca0012_scene().expect("bundled first-flight template must parse");
        let report = preflight(&scene);
        assert!(report.ok, "expected ok, blockers: {:?}", report.blockers);
        assert!(report.blockers.is_empty());
        assert!(report.warnings.is_empty(), "warnings: {:?}", report.warnings);
        assert!(
            report.summary.contains("0012"),
            "summary should mention airfoil: {}",
            report.summary
        );
        assert!(
            report.summary.contains("Reynolds"),
            "summary should mention Reynolds number: {}",
            report.summary
        );
    }

    /// A panel scene between 0.85 and 1.0 Mach used to pass every check and then
    /// be silently clamped to 0.85 inside the solver, which reported a
    /// transonic-ish answer for the caller's Mach 0.95 operating point. The
    /// blocker names the limit and the alternative solver.
    #[test]
    fn mach_above_the_panel_limit_is_blocker() {
        let ok = preflight(&scene(
            r#"{"kind":"naca4","code":"0012"}"#,
            2.0,
            1_000_000.0,
            PANEL_MACH_LIMIT - 0.01,
            9.0,
        ));
        assert!(ok.ok, "blockers: {:?}", ok.blockers);

        let high = preflight(&scene(
            r#"{"kind":"naca4","code":"0012"}"#,
            2.0,
            1_000_000.0,
            PANEL_MACH_LIMIT + 0.05,
            9.0,
        ));
        assert!(!high.ok);
        let b = high
            .blockers
            .iter()
            .find(|b| b.code == "mach_above_panel_limit")
            .expect("mach_above_panel_limit blocker");
        assert!(b.message.contains("0.85"), "message: {}", b.message);
    }

    /// The 3D wing solvers used `mach.clamp(0.0, 0.7)`, so a Mach 0.9 VLM scene
    /// solved as Mach 0.7 and the receipt still named the caller's operating
    /// point. `vlm` and `propwash` share the one limit because both hand the
    /// scene Mach to the same lattice.
    #[test]
    fn mach_above_the_vlm_limit_is_blocker() {
        for solver in [
            r#"{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":24,"n_chord":4}}"#,
            r#"{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":24,"n_chord":4}}"#,
        ] {
            let ok = preflight(&scene_for(solver, VLM_MACH_LIMIT - 0.01));
            assert!(
                ok.blockers.iter().all(|b| b.code != "mach_above_vlm_limit"),
                "Mach just below the limit must pass: {:?}",
                ok.blockers
            );

            let high = preflight(&scene_for(solver, VLM_MACH_LIMIT + 0.05));
            let b = high
                .blockers
                .iter()
                .find(|b| b.code == "mach_above_vlm_limit")
                .unwrap_or_else(|| panic!("mach_above_vlm_limit blocker: {:?}", high.blockers));
            assert!(b.message.contains("0.7"), "message: {}", b.message);
        }

        // The panel blocker and the VLM blocker are not the same thing: a
        // Mach 0.9 panel scene is blocked by the panel limit only.
        let panel = preflight(&scene_for(r#"{"kind":"panel2d"}"#, 0.9));
        assert!(panel.blockers.iter().any(|b| b.code == "mach_above_panel_limit"));
        assert!(!panel.blockers.iter().any(|b| b.code == "mach_above_vlm_limit"));
    }

    #[test]
    fn missing_airfoil_is_blocker() {
        let scene = scene("null", 4.0, 1_000_000.0, 0.0, 9.0);
        let report = preflight(&scene);
        assert!(!report.ok);
        assert_eq!(report.blockers.len(), 1);
        assert_eq!(report.blockers[0].code, "missing_airfoil");
    }

    #[test]
    fn vlm_scene_with_wingless_aircraft_is_blocker() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"now wing","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"now wing","components":[{"name":"fuselage","kind":"fuselage","params":{"kind":"fuselage","length_m":6.0,"max_radius_m":0.8,"axial_stations":13,"radial_points":24}}]}}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(!report.ok);
        assert!(
            report.blockers.iter().any(|b| b.code == "missing_assembly_wing"),
            "blockers: {:?}",
            report.blockers
        );
    }

    #[test]
    fn vlm_scene_with_winged_aircraft_is_ok() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"winged","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"winged","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]}}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(report.ok, "blockers: {:?}", report.blockers);
    }

    #[test]
    fn bad_reynolds_is_blocker() {
        for reynolds in [0.0, -5.0] {
            let scene = scene(
                r#"{"kind": "naca4", "code": "0012"}"#,
                4.0,
                reynolds,
                0.0,
                9.0,
            );
            let report = preflight(&scene);
            assert!(!report.ok);
            assert!(
                report.blockers.iter().any(|b| b.code == "bad_reynolds"),
                "reynolds {reynolds}: {:?}",
                report.blockers
            );
        }
    }

    #[test]
    fn bad_mach_is_blocker() {
        for mach in [1.5, -0.1] {
            let scene = scene(
                r#"{"kind": "naca4", "code": "0012"}"#,
                4.0,
                1_000_000.0,
                mach,
                9.0,
            );
            let report = preflight(&scene);
            assert!(!report.ok);
            assert!(
                report.blockers.iter().any(|b| b.code == "bad_mach"),
                "mach {mach}: {:?}",
                report.blockers
            );
        }
    }

    #[test]
    fn bad_ncrit_is_blocker() {
        let scene = scene(
            r#"{"kind": "naca4", "code": "0012"}"#,
            4.0,
            1_000_000.0,
            0.0,
            0.0,
        );
        let report = preflight(&scene);
        assert!(!report.ok);
        assert!(report.blockers.iter().any(|b| b.code == "bad_ncrit"));
    }

    #[test]
    fn alpha_outside_verified_band_warns() {
        let scene = scene(
            r#"{"kind": "naca4", "code": "0012"}"#,
            15.0,
            1_000_000.0,
            0.0,
            9.0,
        );
        let report = preflight(&scene);
        assert!(report.ok);
        assert!(report.blockers.is_empty());
        assert_eq!(report.warnings.len(), 1);
        assert_eq!(report.warnings[0].code, "alpha_outside_verified_band");
    }

    #[test]
    fn selection_empty_name_is_blocker() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"empty-selection","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"","target":{"kind":"physical_group","group":"solid"}}]}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(!report.ok, "blockers: {:?}", report.blockers);
        assert!(
            report
                .blockers
                .iter()
                .any(|b| b.code == "selection_empty_name" && b.message.contains("non-empty")),
            "blockers: {:?}",
            report.blockers
        );
    }

    #[test]
    fn duplicate_selection_name_is_blocker() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"duplicate-selection","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"duplicate-selection-wing","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"named_selections":[{"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}},{"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}}]}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(!report.ok, "blockers: {:?}", report.blockers);
        assert_eq!(
            report
                .blockers
                .iter()
                .filter(|b| b.code == "duplicate_selection_name")
                .count(),
            1,
            "blockers: {:?}",
            report.blockers
        );
        assert!(
            report
                .blockers
                .iter()
                .any(|b| b.code == "duplicate_selection_name" && b.message.contains("wing_sel")),
            "blockers: {:?}",
            report.blockers
        );
    }

    #[test]
    fn selection_unknown_group_is_blocker() {
        let raws = [
            r#"{"schema_version":"0.1.0","case_name":"unknown-group-with-mesh","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"boundary_sel","target":{"kind":"physical_group","group":"missing"}}]}"#,
            r#"{"schema_version":"0.1.0","case_name":"unknown-group-no-mesh","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"named_selections":[{"name":"boundary_sel","target":{"kind":"physical_group","group":"missing"}}]}"#,
        ];
        for raw in raws {
            let scene = CaseScene::from_json_str(raw).unwrap();
            let report = preflight(&scene);
            assert!(!report.ok, "blockers: {:?}", report.blockers);
            assert!(
                report.blockers.iter().any(|b| {
                    b.code == "selection_unknown_group"
                        && b.message.contains("missing")
                        && b.message.contains("mesh.physical_groups")
                }),
                "blockers: {:?}",
                report.blockers
            );
        }
    }

    #[test]
    fn selection_unknown_component_is_blocker() {
        let raws = [
            r#"{"schema_version":"0.1.0","case_name":"unknown-component-with-aircraft","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"unknown-component-wing","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"named_selections":[{"name":"ghost_sel","target":{"kind":"aircraft_component","component":"ghost_wing"}}]}"#,
            r#"{"schema_version":"0.1.0","case_name":"unknown-component-no-aircraft","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"named_selections":[{"name":"ghost_sel","target":{"kind":"aircraft_component","component":"ghost_wing"}}]}"#,
        ];
        for raw in raws {
            let scene = CaseScene::from_json_str(raw).unwrap();
            let report = preflight(&scene);
            assert!(!report.ok, "blockers: {:?}", report.blockers);
            assert!(
                report.blockers.iter().any(|b| {
                    b.code == "selection_unknown_component"
                        && b.message.contains("ghost_wing")
                        && b.message.contains("aircraft.components")
                }),
                "blockers: {:?}",
                report.blockers
            );
        }
    }

    #[test]
    fn assignment_unknown_selection_is_blocker() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"assignment-unknown-selection","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"assignment-unknown-wing","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"named_selections":[{"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}}],"material_assignments":[{"selection":"no_such_selection","material":"Ti-6Al-4V"}]}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(!report.ok, "blockers: {:?}", report.blockers);
        assert!(
            report.blockers.iter().any(|b| {
                b.code == "assignment_unknown_selection" && b.message.contains("no_such_selection")
            }),
            "blockers: {:?}",
            report.blockers
        );
    }

    #[test]
    fn assignment_conflict_is_blocker() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"assignment-conflict","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"assignment-conflict-wing","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"named_selections":[{"name":"wing_ti","target":{"kind":"aircraft_component","component":"main_wing"}},{"name":"wing_al","target":{"kind":"aircraft_component","component":"main_wing"}}],"material_assignments":[{"selection":"wing_ti","material":"Ti-6Al-4V"},{"selection":"wing_al","material":"Al 7075-T6"}]}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(!report.ok, "blockers: {:?}", report.blockers);
        assert!(
            report.blockers.iter().any(|b| {
                b.code == "assignment_conflict"
                    && b.message.contains("main_wing")
                    && b.message.contains("wing_ti")
                    && b.message.contains("wing_al")
            }),
            "blockers: {:?}",
            report.blockers
        );
    }

    /// A ground description the contact model cannot build is a blocker, not a
    /// warning: `scene validate` must refuse it so the run never starts, and the
    /// message must name the field the physics refuses.
    #[test]
    fn a_ground_that_cannot_be_built_is_a_blocker_naming_the_field() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"bad-ground","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},"terrain":{"extent_m":0.0,"nx":1,"ny":1,"hill_amplitude_m":0.0}}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(!report.ok, "a 1x1 grid over a zero extent is not a terrain");
        let blocker = report
            .blockers
            .iter()
            .find(|b| b.code == "bad_terrain")
            .unwrap_or_else(|| panic!("no bad_terrain blocker: {:?}", report.blockers));
        assert!(
            blocker.message.contains("terrain"),
            "the message must point at the field to fix: {}",
            blocker.message
        );
    }

    /// A valid ground is not a blocker, and a scene without one is unchanged.
    #[test]
    fn a_valid_ground_and_no_ground_are_both_clean() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"hills","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},"terrain":{"extent_m":200.0,"nx":24,"ny":24,"hill_amplitude_m":6.0,"hill_wavelength_m":80.0}}"#;
        let hilly = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&hilly);
        assert!(
            report.blockers.iter().all(|b| b.code != "bad_terrain"),
            "a valid ground must not be refused: {:?}",
            report.blockers
        );

        let plain = scene("{\"kind\":\"naca4\",\"code\":\"0012\"}", 4.0, 1.0e6, 0.0, 9.0);
        let report = preflight(&plain);
        assert!(report.blockers.is_empty(), "blockers: {:?}", report.blockers);
    }

    #[test]
    fn same_material_twice_is_not_a_conflict() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"same-material-twice","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"same-material-wing","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"named_selections":[{"name":"wing_ti","target":{"kind":"aircraft_component","component":"main_wing"}},{"name":"wing_al","target":{"kind":"aircraft_component","component":"main_wing"}}],"material_assignments":[{"selection":"wing_ti","material":"Ti-6Al-4V"},{"selection":"wing_al","material":"Ti-6Al-4V"}]}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(report.ok, "blockers: {:?}", report.blockers);
        assert!(
            report.blockers.is_empty(),
            "blockers: {:?}",
            report.blockers
        );
    }
}
