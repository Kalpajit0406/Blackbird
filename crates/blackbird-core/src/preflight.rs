//! Pre-flight checker for a parsed scene.

use serde::{Deserialize, Serialize};

use crate::aircraft::{ComponentKind, ComponentParams, EngineKind};
use crate::named_selection::{selection_target_problem, SelectionTarget};
use crate::scene::{
    AirfoilSource, CaseScene, SolverChoice, ATTACHED_FLOW_BAND_DEG, MAX_CHT_CELLS,
    MAX_COMPONENT_TESSELLATION,
    MAX_LBM_CPU_CELLS, MAX_LBM_CPU_STEPS, MAX_RANS_CELLS, MAX_RANS_ITERATIONS, MAX_RIGID_BODIES,
    MAX_RIGID_BODY_MASS_KG, MAX_RIGID_DIMENSION_M, MAX_RIGID_DT_S, MAX_RIGID_GRAVITY_M_S2,
    MAX_RIGID_JOINTS, MAX_RIGID_JOINT_COMPLIANCE, MAX_RIGID_JOINT_LENGTH_M,
    MAX_RIGID_MESH_TRIANGLES, MAX_RIGID_MESH_VERTICES, MAX_RIGID_POSITION_M,
    MAX_RIGID_STATIC_MESHES, MAX_RIGID_STEPS,
    MAX_RIGID_TERRAIN_SAMPLES, MAX_RIGID_VELOCITY_M_S, MAX_RIGID_WORK_STEPS, MAX_UNSTEADY_STEPS,
    MAX_VLM_PANELS, MIN_RIGID_BODY_MASS_KG, MIN_RIGID_DIMENSION_M, MIN_RIGID_DT_S,
    MAX_WING_DIMENSION_M,
    RIGID_COLLIDER_SPAWN_DEEP_OVERLAP_FRACTION, RIGID_MASS_RATIO_WARNING,
    RIGID_MESH_SURFACE_TANGENTIAL_TOLERANCE_M,
};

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

/// Sideslip band the flat-panel VLM lattice solves, degrees.
///
/// Mirrors `blackbird_solvers::vlm::VLM_SIDESLIP_BAND_DEG`. A scene's steady
/// crosswind is turned into a sideslip `atan2(lateral, airspeed + axial)` by
/// `blackbird-solvers::scene_run::wind_effects`, and the VLM solves it in its
/// boundary condition and force projection. Past this band the attached-flow
/// linearisation no longer describes a wing, so preflight refuses the scene by
/// name before any solve instead of letting `scene validate` admit a wind that
/// `run` then rejects.
pub const WING_SIDESLIP_BAND_DEG: (f64, f64) = (-30.0, 30.0);

/// The root and tip chord of the wing a VLM scene solves.
///
/// An aircraft assembly wins over the inline wing in both the solver
/// (`aircraft_to_vlm_config` uses the first wing component) and here, so the
/// sideslip preflight check measures the same wing the solve will. `None` when
/// there is no wing to measure; the missing-wing blocker owns that case.
fn vlm_wing_chords(scene: &CaseScene) -> Option<(f64, f64)> {
    if let Some(aircraft) = scene.aircraft.as_ref() {
        return aircraft.components.iter().find_map(|component| {
            match &component.params {
                ComponentParams::Wing {
                    root_chord_m,
                    tip_chord_m,
                    ..
                } => Some((*root_chord_m, *tip_chord_m)),
                _ => None,
            }
        });
    }
    match &scene.solver {
        SolverChoice::Vlm { wing } => Some((wing.root_chord_m, wing.tip_chord_m)),
        _ => None,
    }
}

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

/// Rigid-body scene inputs (step R0).
///
/// A rigid scene that does not state its bodies, its step, or a usable
/// dimension is refused here, before any solve, with the field named.
/// A scene that passes this check is solved by the R3 XPBD evolution
/// in `run_scene`; passing preflight means "the inputs are complete".
fn check_rigid(
    params: &crate::scene::RigidParams,
    blockers: &mut Vec<PreflightIssue>,
    warnings: &mut Vec<PreflightIssue>,
) {
    use crate::scene::RigidShapeSpec;
    if params.bodies.is_empty() {
        blockers.push(PreflightIssue {
            code: "rigid_no_bodies".to_string(),
            message: "rigid scene has no bodies: add at least one body to solver.rigid.bodies, e.g. a static ground plane and a dynamic box".to_string(),
        });
    }
    if !params.dt_s.is_finite() || params.dt_s < MIN_RIGID_DT_S || params.dt_s > MAX_RIGID_DT_S {
        blockers.push(PreflightIssue {
            code: "rigid_bad_dt".to_string(),
            message: format!(
                "solver.rigid.dt_s is {}: dt_s is a fixed XPBD substep, set it to a finite \
                 step between {MIN_RIGID_DT_S} s and {MAX_RIGID_DT_S} s, e.g. 0.016667 \
                 (1/60 s); a larger step tunnels bodies through contacts instead of \
                 simulating them, and a smaller one underflows dt² so the joint \
                 arithmetic (α/dt², force |λ|/dt²) overflows to infinity",
                params.dt_s
            ),
        });
    }
    // Work budget (adversarial cycle 6): the per-field caps admit
    // 8192 joints (or 1024 bodies) × 1e6 substeps, billions of
    // solves in a run path with no mid-solve cancellation.
    let work_steps = (params.bodies.len() as u64 + params.joints.len() as u64)
        .saturating_mul(params.steps as u64);
    if work_steps > MAX_RIGID_WORK_STEPS {
        blockers.push(PreflightIssue {
            code: "rigid_work_budget".to_string(),
            message: format!(
                "rigid scene work is {work_steps} body+joint substeps ({} bodies + {} \
                 joints × {} steps), past the {MAX_RIGID_WORK_STEPS} budget: each body \
                 and joint is solved every substep and the rigid run cannot be \
                 cancelled mid-solve, so this would run effectively forever. Reduce \
                 steps, bodies, or joints",
                params.bodies.len(),
                params.joints.len(),
                params.steps
            ),
        });
    }
    if params.steps == 0 || params.steps > MAX_RIGID_STEPS {
        blockers.push(PreflightIssue {
            code: "rigid_bad_steps".to_string(),
            message: format!(
                "solver.rigid.steps is {}: set it between 1 and {MAX_RIGID_STEPS} substeps \
                 (the brute-force pair loop's resource budget)",
                params.steps
            ),
        });
    }
    if params.bodies.len() > MAX_RIGID_BODIES {
        blockers.push(PreflightIssue {
            code: "rigid_too_many_bodies".to_string(),
            message: format!(
                "solver.rigid.bodies has {} bodies: at most {MAX_RIGID_BODIES} are admitted \
                 (brute-force all-pairs contact detection, ~524k pairs per substep at the cap)",
                params.bodies.len()
            ),
        });
    }
    if params
        .gravity_m_s2
        .iter()
        .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_GRAVITY_M_S2)
    {
        blockers.push(PreflightIssue {
            code: "rigid_bad_gravity".to_string(),
            message: format!(
                "solver.rigid.gravity_m_s2 is {:?}: set it to finite numbers of at most \
                 {MAX_RIGID_GRAVITY_M_S2} m/s² per component, e.g. [0.0, -9.81, 0.0]; past \
                 that the integrated state overflows f64 mid-run",
                params.gravity_m_s2
            ),
        });
    }
    let mut seen: Vec<&str> = Vec::new();
    for body in &params.bodies {
        if body.name.trim().is_empty() {
            blockers.push(PreflightIssue {
                code: "rigid_empty_body_name".to_string(),
                message: "a rigid body has an empty name: bodies are reported and addressed \
                          by name, so give every body a non-empty unique name"
                    .to_string(),
            });
        }
        // A dynamic plane has no finite inertia; the evolution refuses
        // it, so preflight must too (validate/run agreement).
        if !body.is_static && matches!(body.shape, RigidShapeSpec::Plane { .. }) {
            blockers.push(PreflightIssue {
                code: "rigid_dynamic_plane".to_string(),
                message: format!(
                    "rigid body '{}' is a dynamic plane: a plane has no finite inertia, so \
                     it cannot be integrated; set is_static to true, or give the body a \
                     bounded shape (sphere/box/capsule)",
                    body.name
                ),
            });
        }
        // A static body is never integrated, but its stated velocity
        // used to act in contacts as a moving conveyor while its
        // position never moved (measured: a 100 m/s static ground
        // dragged a resting crate to 3.5 m/s). Refuse the
        // contradiction instead of simulating it.
        if body.is_static && body.velocity_m_s.iter().any(|c| *c != 0.0) {
            blockers.push(PreflightIssue {
                code: "rigid_static_velocity".to_string(),
                message: format!(
                    "rigid body '{}' is static but states velocity_m_s {:?}: a static body \
                     never moves, so the velocity would only drag contacting bodies like a \
                     conveyor; set velocity_m_s to [0, 0, 0], or make the body dynamic",
                    body.name, body.velocity_m_s
                ),
            });
        }
        if seen.contains(&body.name.as_str()) {
            blockers.push(PreflightIssue {
                code: "rigid_duplicate_body_name".to_string(),
                message: format!(
                    "rigid body name '{}' is declared more than once: rename one of the bodies so every name is unique",
                    body.name
                ),
            });
        } else {
            seen.push(body.name.as_str());
        }
        if !body.mass_kg.is_finite()
            || body.mass_kg < 0.0
            || (!body.is_static
                && !(MIN_RIGID_BODY_MASS_KG..=MAX_RIGID_BODY_MASS_KG).contains(&body.mass_kg))
        {
            blockers.push(PreflightIssue {
                code: "rigid_bad_mass".to_string(),
                message: format!(
                    "rigid body '{}' has mass_kg {}: a dynamic body needs a finite mass \
                     between {MIN_RIGID_BODY_MASS_KG} and {MAX_RIGID_BODY_MASS_KG} kg (past \
                     that inverse mass or total energy overflows f64); a static body \
                     needs a finite mass of zero or more",
                    body.name, body.mass_kg
                ),
            });
        }
        if body
            .position_m
            .iter()
            .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_POSITION_M)
            || body
                .velocity_m_s
                .iter()
                .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_VELOCITY_M_S)
        {
            blockers.push(PreflightIssue {
                code: "rigid_bad_position".to_string(),
                message: format!(
                    "rigid body '{}' has a position_m component that is non-finite or \
                     past {MAX_RIGID_POSITION_M} m, or a velocity_m_s component that \
                     is non-finite or past {MAX_RIGID_VELOCITY_M_S} m/s: set \
                     position_m to scene-scale coordinates (past the cap contact \
                     offsets drown in f64 rounding and the solve is noise with a \
                     success label) and velocity_m_s to scene-scale speeds (past \
                     the cap kinetic energy overflows f64)",
                    body.name
                ),
            });
        }
        let dim_bad = |v: f64| {
            !v.is_finite() || !(MIN_RIGID_DIMENSION_M..=MAX_RIGID_DIMENSION_M).contains(&v)
        };
        let shape_bad: Option<String> = match body.shape {
            RigidShapeSpec::Sphere { radius_m } if dim_bad(radius_m) => {
                Some(format!("sphere radius_m {radius_m}"))
            }
            RigidShapeSpec::Box { half_extents_m } => half_extents_m
                .iter()
                .enumerate()
                .find(|(_, h)| dim_bad(**h))
                .map(|(axis, h)| format!("box half_extents_m[{axis}] {h}")),
            RigidShapeSpec::Capsule {
                radius_m,
                half_height_m,
            } if dim_bad(radius_m)
                || !half_height_m.is_finite()
                || half_height_m < 0.0
                || half_height_m > MAX_RIGID_DIMENSION_M =>
            {
                Some(format!(
                    "capsule radius_m {radius_m}, half_height_m {half_height_m}"
                ))
            }
            RigidShapeSpec::Plane { normal, offset_m } => {
                // Scale-free check: [0, 1e-300, 0] and [0, 1e308, 0]
                // are perfectly good directions whose squared length
                // under/overflows f64 (adversarial cycle 4).
                let max_abs = normal.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                if !offset_m.is_finite() || offset_m.abs() > MAX_RIGID_DIMENSION_M {
                    Some(format!("plane offset_m {offset_m}"))
                } else if !max_abs.is_finite() || max_abs <= 0.0 {
                    Some(format!("plane normal {normal:?}"))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(detail) = shape_bad {
            blockers.push(PreflightIssue {
                code: "rigid_bad_shape".to_string(),
                message: format!(
                    "rigid body '{}' has an invalid shape ({}): set every shape dimension \
                     to a finite number between {MIN_RIGID_DIMENSION_M} and \
                     {MAX_RIGID_DIMENSION_M} m (outside that inertia over/underflows \
                     f64), a plane offset within the same magnitude, and a plane normal \
                     to a non-zero finite vector",
                    body.name, detail
                ),
            });
        }
        // A plane is stated in body space, so a non-zero position
        // shifts the surface away from where `offset_m` alone puts
        // it (adversarial cycles 4-5: plane at y=100, offset 0, crate
        // at y=1 is 99.5 m inside the ground and launches). The
        // semantics are consistent; the surprise is not labelled
        // anywhere a scene author would see it, so name the surface
        // actually placed. A plane at the origin states its surface
        // with offset alone and stays silent.
        if let RigidShapeSpec::Plane { normal, offset_m } = body.shape {
            if body.position_m.iter().any(|c| *c != 0.0)
                && body.position_m.iter().all(|c| c.is_finite())
                && offset_m.is_finite()
            {
                let max_abs = normal.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                if max_abs.is_finite() && max_abs > 0.0 {
                    let scaled = [
                        normal[0] / max_abs,
                        normal[1] / max_abs,
                        normal[2] / max_abs,
                    ];
                    let scaled_len =
                        (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2])
                            .sqrt();
                    let unit = [
                        scaled[0] / scaled_len,
                        scaled[1] / scaled_len,
                        scaled[2] / scaled_len,
                    ];
                    let along = offset_m / (max_abs * scaled_len);
                    let surface_point = [
                        body.position_m[0] + unit[0] * along,
                        body.position_m[1] + unit[1] * along,
                        body.position_m[2] + unit[2] * along,
                    ];
                    warnings.push(PreflightIssue {
                        code: "rigid_plane_position_offset".to_string(),
                        message: format!(
                            "rigid plane '{}' states position_m {:?} and offset_m {offset_m}: \
                             the plane is body-space, so position and offset add along the \
                             normal and the surface passes through {surface_point:?}, not \
                             where offset_m alone puts it. To place the surface by offset \
                             in world coordinates set position_m to [0, 0, 0]; to place it \
                             by position set offset_m to 0",
                            body.name, body.position_m
                        ),
                    });
                }
            }
        }
    }
    // Extreme dynamic mass ratio: the contact solve is measured to
    // sink, crush, or eject the light body in a stack past ~50:1
    // (70:1 crushed through the ground, 10^4:1 ejected metres, and
    // more iterations made it worse, adversarial cycle 5). A warning,
    // not a blocker: bodies that never contact each other are fine,
    // and static bodies are infinite mass by design. The rigid run
    // report repeats this warning beside the measured result.
    let dynamic: Vec<&crate::scene::RigidBodySpec> = params
        .bodies
        .iter()
        .filter(|b| !b.is_static && b.mass_kg.is_finite() && b.mass_kg > 0.0)
        .collect();
    if let (Some(lightest), Some(heaviest)) = (
        dynamic
            .iter()
            .min_by(|a, b| a.mass_kg.total_cmp(&b.mass_kg)),
        dynamic
            .iter()
            .max_by(|a, b| a.mass_kg.total_cmp(&b.mass_kg)),
    ) {
        let ratio = heaviest.mass_kg / lightest.mass_kg;
        if ratio >= RIGID_MASS_RATIO_WARNING {
            warnings.push(PreflightIssue {
                code: "rigid_extreme_mass_ratio".to_string(),
                message: format!(
                    "rigid dynamic mass ratio is {ratio:.3e}:1 ('{}' {} kg under '{}' {} kg), \
                     at or past the {RIGID_MASS_RATIO_WARNING}:1 warning threshold: the \
                     coupled contact solve is measured to hold an aligned equal-box \
                     stack at rest for 600 steps to 10^7:1 and yawed/pitched-heavy \
                     equal-box stacks at rest for 600 steps (5-degree yaw to \
                     1000:1, 1-degree pitch at every measured ratio \
                     10:1..1000:1, 1-degree pitched-light and yaw+pitch \
                     stacks at 10:1/50:1), but sliding \
                     heavy-on-light contact squirts the light body backward \
                     metres at 10^4:1 with 0.017-0.042 m transient penetration \
                     at 10:1..10^4:1 (cycle 10), a \
                     pitched-interface tower tips and a tilted-gravity stack \
                     shears, alternating-yaw towers rest at 33/48 boxes past \
                     the 256-point support bound under labelled partial \
                     selection (degrading at 64; the 16-box tower's step-505 \
                     narrowphase hang is fixed in cycle 10), a support subset \
                     past the 256-point iterative coupled bound is only \
                     partially coupled (decimated/load-selected, labelled with \
                     counts; measured cycle 10 to degrade a layered \
                     heavy-over-light pile at 100:1 and collapse taller \
                     towers), and other \
                     extreme-ratio geometries are unproven. The threshold is a \
                     naming line, not \
                     a safety boundary below it. Bring the masses closer, make the \
                     heavy body static if it is meant to be immovable, or treat \
                     any contact between them as unproven",
                    lightest.name, lightest.mass_kg, heaviest.name, heaviest.mass_kg
                ),
            });
        }
    }
    check_rigid_joints(params, blockers);
    check_rigid_colliders(params, blockers, warnings);
}

/// Rigid static colliders (step R8): terrain heightfield and
/// triangle meshes. Mirrors `blackbird-rigid`'s construction
/// validation so `scene validate` and `run` agree: a grid under
/// 2x2, a heights length that is not rows*cols, non-finite
/// heights, non-positive spacing, over-budget counts, empty or
/// duplicate mesh names (body names included), non-finite
/// vertices, out-of-range indices, and degenerate triangles are
/// refused here, not silently repaired in the solve.
fn check_rigid_colliders(
    params: &crate::scene::RigidParams,
    blockers: &mut Vec<PreflightIssue>,
    warnings: &mut Vec<PreflightIssue>,
) {
    let blockers_before = blockers.len();
    if let Some(terrain) = &params.terrain {
        let bad = |detail: String| PreflightIssue {
            code: "rigid_bad_terrain".to_string(),
            message: format!(
                "solver.rigid.terrain is invalid ({detail}): state a grid of at least                  2x2 finite heights with positive finite spacing"
            ),
        };
        if terrain.rows < 2 || terrain.cols < 2 {
            blockers.push(bad(format!(
                "rows {} x cols {} has no surface",
                terrain.rows, terrain.cols
            )));
        }
        match terrain.rows.checked_mul(terrain.cols) {
            Some(samples) if samples > MAX_RIGID_TERRAIN_SAMPLES => {
                blockers.push(bad(format!(
                    "{samples} height samples is over the {MAX_RIGID_TERRAIN_SAMPLES} budget"
                )));
            }
            Some(samples) if terrain.heights_m.len() != samples => {
                blockers.push(bad(format!(
                    "heights_m has {} entries but rows {} x cols {} needs {samples}",
                    terrain.heights_m.len(),
                    terrain.rows,
                    terrain.cols
                )));
            }
            None => blockers.push(bad(format!(
                "rows {} x cols {} overflows the sample count",
                terrain.rows, terrain.cols
            ))),
            _ => {}
        }
        // World-coordinate cap (adversarial cycle 7), same bound
        // as body positions: origin/height at 1e308 validated
        // clean and then NaN'd or energy-refused at run, and a
        // spacing at 1e-308/1e308 makes the bilinear slope
        // overflow/underflow to a NaN normal.
        if terrain
            .origin_xz_m
            .iter()
            .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_POSITION_M)
        {
            blockers.push(bad(format!(
                "origin_xz_m {:?} is not finite or is past {MAX_RIGID_POSITION_M} m",
                terrain.origin_xz_m
            )));
        }
        for (axis, spacing) in terrain.spacing_xz_m.iter().enumerate() {
            if !spacing.is_finite()
                || !(MIN_RIGID_DIMENSION_M..=MAX_RIGID_DIMENSION_M).contains(spacing)
            {
                blockers.push(bad(format!(
                    "spacing_xz_m[{axis}] {spacing} is outside \
                     {MIN_RIGID_DIMENSION_M}..={MAX_RIGID_DIMENSION_M} m"
                )));
            }
        }
        if let Some((index, height)) = terrain
            .heights_m
            .iter()
            .enumerate()
            .find(|(_, h)| !h.is_finite() || h.abs() > MAX_RIGID_POSITION_M)
        {
            blockers.push(bad(format!(
                "heights_m[{index}] {height} is not finite or is past \
                 {MAX_RIGID_POSITION_M} m"
            )));
        }
    }
    if params.static_meshes.len() > MAX_RIGID_STATIC_MESHES {
        blockers.push(PreflightIssue {
            code: "rigid_too_many_meshes".to_string(),
            message: format!(
                "solver.rigid.static_meshes has {} meshes: at most                  {MAX_RIGID_STATIC_MESHES} are admitted",
                params.static_meshes.len()
            ),
        });
    }
    let mut seen: Vec<&str> = params.bodies.iter().map(|b| b.name.as_str()).collect();
    for mesh in &params.static_meshes {
        let bad = |detail: String| PreflightIssue {
            code: "rigid_bad_mesh".to_string(),
            message: format!(
                "rigid static mesh '{}' is invalid ({detail}): fix the mesh export or                  the solver.rigid.static_meshes entry",
                mesh.name
            ),
        };
        if mesh.name.trim().is_empty() {
            blockers.push(bad("mesh name is empty".into()));
        }
        if seen.contains(&mesh.name.as_str()) {
            blockers.push(bad(
                "mesh name is declared more than once (body and mesh names share one                  namespace in reports)"
                    .into(),
            ));
        } else {
            seen.push(mesh.name.as_str());
        }
        if mesh.vertices_m.is_empty() || mesh.vertices_m.len() > MAX_RIGID_MESH_VERTICES {
            blockers.push(bad(format!(
                "{} vertices is outside 1..={MAX_RIGID_MESH_VERTICES}",
                mesh.vertices_m.len()
            )));
        }
        if mesh.triangles.is_empty() || mesh.triangles.len() > MAX_RIGID_MESH_TRIANGLES {
            blockers.push(bad(format!(
                "{} triangles is outside 1..={MAX_RIGID_MESH_TRIANGLES}",
                mesh.triangles.len()
            )));
        }
        if let Some((index, vertex)) = mesh
            .vertices_m
            .iter()
            .enumerate()
            .find(|(_, v)| {
                v.iter()
                    .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_POSITION_M)
            })
        {
            blockers.push(bad(format!(
                "vertex {index} {vertex:?} is not finite or is past \
                 {MAX_RIGID_POSITION_M} m (world-coordinate cap: past it the \
                 closest-point arithmetic NaNs or reports a huge triangle as \
                 degenerate)"
            )));
            continue;
        }
        for (index, tri) in mesh.triangles.iter().enumerate() {
            if let Some(&vertex) = tri.iter().find(|&&v| v as usize >= mesh.vertices_m.len()) {
                blockers.push(bad(format!(
                    "triangle {index} names vertex {vertex}, but the mesh has {} vertices",
                    mesh.vertices_m.len()
                )));
                break;
            }
            let a = mesh.vertices_m[tri[0] as usize];
            let b = mesh.vertices_m[tri[1] as usize];
            let c = mesh.vertices_m[tri[2] as usize];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let len_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
            if !(len_sq > 0.0 && len_sq.is_finite()) {
                blockers.push(bad(format!(
                    "triangle {index} {tri:?} is degenerate (zero area: repeated or                      collinear vertices)"
                )));
                break;
            }
        }
    }
    // Spawn deep overlap is only measured on colliders that
    // passed construction validation above; a refused scene
    // already names its blockers.
    if blockers.len() == blockers_before {
        check_rigid_collider_spawn_overlap(params, warnings);
    }
}

/// Probe/corner x triangle budget for the preflight spawn
/// deep-overlap mesh scan (refresh cycle 8). Preflight has no
/// BVH (that lives in `blackbird-rigid`), so the scan is brute
/// force; past this many closest-triangle checks the mesh is
/// named `rigid_collider_spawn_overlap_unchecked` instead of
/// hanging `scene validate`, and the rigid run report (BVH
/// query) remains the exact check.
const MAX_SPAWN_OVERLAP_MESH_CHECKS: u64 = 4_000_000;

type V3 = [f64; 3];
fn vsub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vadd(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn vscale(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn vdot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn vcross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn vlen(a: V3) -> f64 {
    vdot(a, a).sqrt()
}

/// Closest point on a triangle (Ericson region tests), mirroring
/// `blackbird-rigid`'s query so preflight and the run report
/// measure the same penetration for a scene-stated body (scene
/// bodies carry no rotation, so probe/corner placement matches
/// exactly).
fn closest_point_triangle(point: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = vsub(b, a);
    let ac = vsub(c, a);
    let ap = vsub(point, a);
    let d1 = vdot(ab, ap);
    let d2 = vdot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = vsub(point, b);
    let d3 = vdot(ab, bp);
    let d4 = vdot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return vadd(a, vscale(ab, d1 / (d1 - d3)));
    }
    let cp = vsub(point, c);
    let d5 = vdot(ab, cp);
    let d6 = vdot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return vadd(a, vscale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vadd(b, vscale(vsub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    vadd(a, vadd(vscale(ab, vb * denom), vscale(ac, vc * denom)))
}

/// Signed distance to a triangle: distance to the closest point,
/// signed by the winding normal's side (the rigid mesh
/// convention).
fn triangle_signed_distance(point: V3, a: V3, b: V3, c: V3) -> f64 {
    triangle_signed_distance_tangential(point, a, b, c).0
}

/// Signed distance plus the tangential offset from the closest
/// point in the triangle's plane [m]: the over-the-surface
/// measure the spawn deep-overlap check guards on (see
/// `RIGID_MESH_SURFACE_TANGENTIAL_TOLERANCE_M`), mirroring
/// `blackbird-rigid`'s mesh measurement so a body beside a
/// distant open mesh does not false-warn in validate while the
/// run stays silent (or vice versa).
fn triangle_signed_distance_tangential(point: V3, a: V3, b: V3, c: V3) -> (f64, f64) {
    let closest = closest_point_triangle(point, a, b, c);
    let delta = vsub(point, closest);
    let distance = vlen(delta);
    let normal = vcross(vsub(b, a), vsub(c, a));
    let normal_len = vlen(normal);
    let tangential = if normal_len > 0.0 {
        let n = vscale(normal, 1.0 / normal_len);
        vlen(vsub(delta, vscale(n, vdot(n, delta))))
    } else {
        f64::INFINITY
    };
    if vdot(normal, delta) < 0.0 {
        (-distance, tangential)
    } else {
        (distance, tangential)
    }
}

/// Bilinear terrain height + patch normal, mirroring
/// `Heightfield::sample`; `None` outside the footprint.
fn terrain_sample(terrain: &crate::scene::RigidTerrainSpec, x: f64, z: f64) -> Option<(f64, V3)> {
    let gx = (x - terrain.origin_xz_m[0]) / terrain.spacing_xz_m[0];
    let gz = (z - terrain.origin_xz_m[1]) / terrain.spacing_xz_m[1];
    if gx < 0.0 || gz < 0.0 || gx > (terrain.cols - 1) as f64 || gz > (terrain.rows - 1) as f64 {
        return None;
    }
    let col = (gx.floor() as usize).min(terrain.cols - 2);
    let row = (gz.floor() as usize).min(terrain.rows - 2);
    let u = gx - col as f64;
    let v = gz - row as f64;
    let h = |r: usize, c: usize| terrain.heights_m[r * terrain.cols + c];
    let (h00, h10, h01, h11) = (
        h(row, col),
        h(row, col + 1),
        h(row + 1, col),
        h(row + 1, col + 1),
    );
    let height = (h00 * (1.0 - u) + h10 * u) * (1.0 - v) + (h01 * (1.0 - u) + h11 * u) * v;
    let dh_dx = ((h10 - h00) * (1.0 - v) + (h11 - h01) * v) / terrain.spacing_xz_m[0];
    let dh_dz = ((h01 - h00) * (1.0 - u) + (h11 - h10) * u) / terrain.spacing_xz_m[1];
    let normal = [-dh_dx, 1.0, -dh_dz];
    let len = vlen(normal);
    Some((height, vscale(normal, 1.0 / len)))
}

/// Sphere-probe penetration into the triangulated terrain,
/// mirroring `Heightfield::closest_signed_distance_disc`
/// (cells the XZ disc overlaps, fixed p00-p11 diagonal,
/// closest triangle decides). `None` when separated or the
/// disc misses the footprint.
fn terrain_probe_penetration(
    terrain: &crate::scene::RigidTerrainSpec,
    centre: V3,
    radius: f64,
) -> Option<f64> {
    let max_x = terrain.origin_xz_m[0] + (terrain.cols - 1) as f64 * terrain.spacing_xz_m[0];
    let max_z = terrain.origin_xz_m[1] + (terrain.rows - 1) as f64 * terrain.spacing_xz_m[1];
    if centre[0] + radius < terrain.origin_xz_m[0]
        || centre[0] - radius > max_x
        || centre[2] + radius < terrain.origin_xz_m[1]
        || centre[2] - radius > max_z
    {
        return None;
    }
    let cell_range = |c: f64, origin: f64, spacing: f64, count: usize| {
        let lo = ((c - radius - origin) / spacing)
            .floor()
            .clamp(0.0, (count - 2) as f64) as usize;
        let hi = ((c + radius - origin) / spacing)
            .floor()
            .clamp(0.0, (count - 2) as f64) as usize;
        (lo, hi)
    };
    let (col_lo, col_hi) = cell_range(
        centre[0],
        terrain.origin_xz_m[0],
        terrain.spacing_xz_m[0],
        terrain.cols,
    );
    let (row_lo, row_hi) = cell_range(
        centre[2],
        terrain.origin_xz_m[1],
        terrain.spacing_xz_m[1],
        terrain.rows,
    );
    let pos = |row: usize, col: usize| {
        [
            terrain.origin_xz_m[0] + col as f64 * terrain.spacing_xz_m[0],
            terrain.heights_m[row * terrain.cols + col],
            terrain.origin_xz_m[1] + row as f64 * terrain.spacing_xz_m[1],
        ]
    };
    let mut best: Option<f64> = None;
    for row in row_lo..=row_hi {
        for col in col_lo..=col_hi {
            let (p00, p10, p01, p11) = (
                pos(row, col),
                pos(row, col + 1),
                pos(row + 1, col),
                pos(row + 1, col + 1),
            );
            for (a, b, c) in [(p00, p11, p10), (p00, p01, p11)] {
                // Closest triangle decides (geometric depth),
                // mirroring Heightfield::closest_signed_distance_disc;
                // the clamp's maximum-penetration triangle would
                // overstate depth below the surface.
                let signed = triangle_signed_distance(centre, a, b, c);
                if best.is_none_or(|prev: f64| signed.abs() < prev.abs()) {
                    best = Some(signed);
                }
            }
        }
    }
    best.and_then(|signed| {
        let pen = radius - signed;
        (pen > 0.0).then_some(pen)
    })
}

/// Collider-spawn deep-overlap warning (refresh cycle 8): a
/// dynamic body whose deepest spawn penetration into the
/// terrain or a static mesh exceeds
/// `RIGID_COLLIDER_SPAWN_DEEP_OVERLAP_FRACTION` of its smallest
/// dimension is named here and, with identical wording, in the
/// rigid run report. Same probe/corner sampling as the clamp,
/// plus the cycle-10 vertex-in-face depth (collider vertices/
/// nodes against the axis-aligned box volume or capsule core
/// segment, bounded scan mirrored from the rigid side), and a
/// shallow/resting spawn does not warn.
fn check_rigid_collider_spawn_overlap(
    params: &crate::scene::RigidParams,
    warnings: &mut Vec<PreflightIssue>,
) {
    use crate::scene::RigidShapeSpec;
    if params.terrain.is_none() && params.static_meshes.is_empty() {
        return;
    }
    // Per dynamic body: probe spheres (centre, radius), box
    // corners, smallest dimension.
    struct SpawnBody<'a> {
        name: &'a str,
        probes: Vec<(V3, f64)>,
        corners: Vec<V3>,
        smallest_m: f64,
        position_m: V3,
        /// Box half extents for the vertex-in-face depth.
        box_half_m: Option<V3>,
        /// Capsule (radius, half height) for the vertex depth;
        /// axis is Y here as in the probe sampling above.
        capsule_m: Option<(f64, f64)>,
    }
    let mut bodies: Vec<SpawnBody> = Vec::new();
    for body in &params.bodies {
        if body.is_static || body.position_m.iter().any(|c| !c.is_finite()) {
            continue;
        }
        let p = body.position_m;
        let (probes, corners, smallest_m, box_half_m, capsule_m) = match body.shape {
            RigidShapeSpec::Sphere { radius_m } if radius_m.is_finite() && radius_m > 0.0 => {
                (vec![(p, radius_m)], Vec::new(), 2.0 * radius_m, None, None)
            }
            RigidShapeSpec::Capsule {
                radius_m,
                half_height_m,
            } if radius_m.is_finite() && radius_m > 0.0 && half_height_m.is_finite() => (
                vec![
                    ([p[0], p[1] + half_height_m, p[2]], radius_m),
                    ([p[0], p[1] - half_height_m, p[2]], radius_m),
                    (p, radius_m),
                ],
                Vec::new(),
                2.0 * radius_m,
                None,
                Some((radius_m, half_height_m)),
            ),
            RigidShapeSpec::Box { half_extents_m }
                if half_extents_m.iter().all(|h| h.is_finite() && *h > 0.0) =>
            {
                let mut corners = Vec::with_capacity(8);
                for i in 0..8 {
                    corners.push([
                        p[0] + if i & 1 == 0 {
                            -half_extents_m[0]
                        } else {
                            half_extents_m[0]
                        },
                        p[1] + if i & 2 == 0 {
                            -half_extents_m[1]
                        } else {
                            half_extents_m[1]
                        },
                        p[2] + if i & 4 == 0 {
                            -half_extents_m[2]
                        } else {
                            half_extents_m[2]
                        },
                    ]);
                }
                let smallest = 2.0 * half_extents_m.iter().copied().fold(f64::INFINITY, f64::min);
                (Vec::new(), corners, smallest, Some(half_extents_m), None)
            }
            _ => continue,
        };
        bodies.push(SpawnBody {
            name: &body.name,
            probes,
            corners,
            smallest_m,
            position_m: p,
            box_half_m,
            capsule_m,
        });
    }
    let warn = |warnings: &mut Vec<PreflightIssue>,
                body: &SpawnBody,
                collider: &str,
                kind: &str,
                pen: f64| {
        let threshold = RIGID_COLLIDER_SPAWN_DEEP_OVERLAP_FRACTION * body.smallest_m;
        if pen > threshold {
            warnings.push(PreflightIssue {
                code: "rigid_collider_spawn_deep_overlap".to_string(),
                message: format!(
                    "rigid_collider_spawn_deep_overlap: dynamic body '{}' spawns deeply \
                     overlapping static collider '{collider}' ({kind}): deepest penetration \
                     {pen:.3} m exceeds {threshold:.3} m (half its smallest dimension \
                     {:.3} m; past that the probe centre/corner/vertex is inside the collider, \
                     not a resting contact). The collider clamp will eject it along the \
                     shortest exit and inject energy the initial conditions do not \
                     contain, so its early motion is an artefact, not dynamics. Move \
                     '{}' outside '{collider}' or move/shrink the collider; a shallow or \
                     resting spawn contact (penetration at most the threshold) does not warn",
                    body.name, body.smallest_m, body.name
                ),
            });
        }
    };
    // Vertex-in-face depth (cycle 10), mirroring the rigid
    // bounded vertex scan: box depth is the min-axis depth of
    // the vertex inside the box; capsule depth is radius minus
    // distance to the core segment.
    let vertex_pen = |body: &SpawnBody, vertex: V3| -> f64 {
        if let Some(half) = body.box_half_m {
            (0..3)
                .map(|axis| half[axis] - (vertex[axis] - body.position_m[axis]).abs())
                .fold(f64::INFINITY, f64::min)
        } else if let Some((radius, half_height)) = body.capsule_m {
            let t = (vertex[1] - body.position_m[1]).clamp(-half_height, half_height);
            let closest = [
                body.position_m[0],
                body.position_m[1] + t,
                body.position_m[2],
            ];
            radius - vlen(vsub(vertex, closest))
        } else {
            f64::NEG_INFINITY
        }
    };
    if let Some(terrain) = &params.terrain {
        for body in &bodies {
            let mut pen = 0.0_f64;
            for &(centre, radius) in &body.probes {
                if let Some(p) = terrain_probe_penetration(terrain, centre, radius) {
                    pen = pen.max(p);
                }
            }
            for corner in &body.corners {
                if let Some((height, normal)) = terrain_sample(terrain, corner[0], corner[2]) {
                    pen = pen.max(-(corner[1] - height) * normal[1]);
                }
            }
            // Terrain nodes in the body XZ window, strided past
            // the rigid scan cap (16_384) as on the rigid side.
            if body.box_half_m.is_some() || body.capsule_m.is_some() {
                let reach = body
                    .box_half_m
                    .map(|half| half[0].max(half[2]))
                    .unwrap_or_else(|| body.capsule_m.map(|(r, _)| r).unwrap_or(0.0));
                let range = |centre: f64, origin: f64, spacing: f64, count: usize| {
                    let lo = ((centre - reach - origin) / spacing)
                        .ceil()
                        .clamp(0.0, (count - 1) as f64) as usize;
                    let hi = ((centre + reach - origin) / spacing)
                        .floor()
                        .clamp(0.0, (count - 1) as f64) as usize;
                    (lo, hi)
                };
                let (col_lo, col_hi) = range(
                    body.position_m[0],
                    terrain.origin_xz_m[0],
                    terrain.spacing_xz_m[0],
                    terrain.cols,
                );
                let (row_lo, row_hi) = range(
                    body.position_m[2],
                    terrain.origin_xz_m[1],
                    terrain.spacing_xz_m[1],
                    terrain.rows,
                );
                if col_lo <= col_hi && row_lo <= row_hi {
                    let cols = col_hi - col_lo + 1;
                    let rows = row_hi - row_lo + 1;
                    let mut stride = 1usize;
                    while rows.div_ceil(stride).saturating_mul(cols.div_ceil(stride)) > 16_384 {
                        stride += 1;
                    }
                    let mut row = row_lo;
                    while row <= row_hi {
                        let mut col = col_lo;
                        while col <= col_hi {
                            let node = [
                                terrain.origin_xz_m[0] + col as f64 * terrain.spacing_xz_m[0],
                                terrain.heights_m[row * terrain.cols + col],
                                terrain.origin_xz_m[1] + row as f64 * terrain.spacing_xz_m[1],
                            ];
                            pen = pen.max(vertex_pen(body, node));
                            col += stride;
                        }
                        row += stride;
                    }
                }
            }
            warn(warnings, body, "terrain", "heightfield", pen);
        }
    }
    for mesh in &params.static_meshes {
        let points: u64 = bodies
            .iter()
            .map(|b| (b.probes.len() + b.corners.len()) as u64)
            .sum();
        // Vertex-in-face scan (cycle 10): one depth check per
        // body per mesh vertex, in the same budget.
        let checks = points
            .saturating_mul(mesh.triangles.len() as u64)
            .saturating_add((bodies.len() as u64).saturating_mul(mesh.vertices_m.len() as u64));
        if checks > MAX_SPAWN_OVERLAP_MESH_CHECKS {
            warnings.push(PreflightIssue {
                code: "rigid_collider_spawn_overlap_unchecked".to_string(),
                message: format!(
                    "rigid_collider_spawn_overlap_unchecked: preflight did not scan dynamic \
                     bodies against static mesh '{}' for spawn deep overlap ({checks} \
                     probe/corner x triangle checks past the \
                     {MAX_SPAWN_OVERLAP_MESH_CHECKS} preflight budget; preflight has no \
                     BVH). The rigid run report checks it exactly and names any deep \
                     overlap there; a clean validate here does not clear this mesh",
                    mesh.name
                ),
            });
            continue;
        }
        for body in &bodies {
            let mut pen = 0.0_f64;
            // Geometric depth with the over-the-surface
            // tangential guard, mirroring the rigid run report:
            // a point below a distant open mesh's plane
            // extension is beside it, not deep inside it.
            let signed_dist = |point: V3| {
                let mut best: Option<(f64, f64)> = None;
                for tri in &mesh.triangles {
                    let (signed, tangential) = triangle_signed_distance_tangential(
                        point,
                        mesh.vertices_m[tri[0] as usize],
                        mesh.vertices_m[tri[1] as usize],
                        mesh.vertices_m[tri[2] as usize],
                    );
                    // Closest triangle decides; ties keep the
                    // earlier triangle, as in the rigid BVH query.
                    if best.is_none_or(|prev: (f64, f64)| signed.abs() < prev.0.abs()) {
                        best = Some((signed, tangential));
                    }
                }
                match best {
                    Some((signed, tangential))
                        if tangential <= RIGID_MESH_SURFACE_TANGENTIAL_TOLERANCE_M =>
                    {
                        signed
                    }
                    _ => f64::INFINITY,
                }
            };
            for &(centre, radius) in &body.probes {
                pen = pen.max(radius - signed_dist(centre));
            }
            for corner in &body.corners {
                pen = pen.max(-signed_dist(*corner));
            }
            for vertex in &mesh.vertices_m {
                pen = pen.max(vertex_pen(body, *vertex));
            }
            warn(warnings, body, &mesh.name, "mesh", pen);
        }
    }
}

/// Rigid joint inputs (step R6). Mirrors `blackbird-rigid`'s joint
/// validation so `scene validate` and `run` agree: a joint naming a
/// missing body, joining a body to itself, joining two static
/// bodies (nothing can move, so the constraint can never act),
/// anchored on a plane (no finite anchor frame), or carrying a
/// field its kind does not use is refused here, not silently
/// ignored in the solve.
fn check_rigid_joints(params: &crate::scene::RigidParams, blockers: &mut Vec<PreflightIssue>) {
    use crate::scene::{RigidJointKindSpec, RigidShapeSpec};
    if params.joints.len() > MAX_RIGID_JOINTS {
        blockers.push(PreflightIssue {
            code: "rigid_too_many_joints".to_string(),
            message: format!(
                "solver.rigid.joints has {} joints: at most {MAX_RIGID_JOINTS} are admitted \
                 (each joint is solved every position iteration of every substep)",
                params.joints.len()
            ),
        });
    }
    let mut seen: Vec<&str> = Vec::new();
    for joint in &params.joints {
        let mut bad = |code: &str, message: String| {
            blockers.push(PreflightIssue {
                code: code.to_string(),
                message,
            });
        };
        if joint.name.trim().is_empty() {
            bad(
                "rigid_empty_joint_name",
                "a rigid joint has an empty name: joints are reported by name (including \
                 break state), so give every joint a non-empty unique name"
                    .to_string(),
            );
        }
        if seen.contains(&joint.name.as_str()) {
            bad(
                "rigid_duplicate_joint_name",
                format!(
                    "rigid joint name '{}' is declared more than once: rename one of the \
                     joints so every name is unique",
                    joint.name
                ),
            );
        } else {
            seen.push(joint.name.as_str());
        }
        let body_a = params.bodies.iter().find(|b| b.name == joint.body_a);
        let body_b = params.bodies.iter().find(|b| b.name == joint.body_b);
        if body_a.is_none() || body_b.is_none() {
            let missing = if body_a.is_none() {
                &joint.body_a
            } else {
                &joint.body_b
            };
            bad(
                "rigid_joint_missing_body",
                format!(
                    "rigid joint '{}' names body '{missing}', which is not in \
                     solver.rigid.bodies: joint body_a/body_b must be declared body names",
                    joint.name
                ),
            );
        }
        if joint.body_a == joint.body_b {
            bad(
                "rigid_joint_self",
                format!(
                    "rigid joint '{}' joins body '{}' to itself: a joint constrains two \
                     different bodies",
                    joint.name, joint.body_a
                ),
            );
        }
        if let (Some(a), Some(b)) = (body_a, body_b) {
            if a.is_static && b.is_static {
                bad(
                    "rigid_joint_both_static",
                    format!(
                        "rigid joint '{}' joins two static bodies ('{}', '{}'): neither can \
                         move, so the constraint can never act; make at least one body dynamic",
                        joint.name, joint.body_a, joint.body_b
                    ),
                );
            }
            for body in [a, b] {
                if matches!(body.shape, RigidShapeSpec::Plane { .. }) {
                    bad(
                        "rigid_joint_plane_body",
                        format!(
                            "rigid joint '{}' is anchored on plane body '{}': a plane has no \
                             finite anchor frame or inertia; anchor the joint on a bounded \
                             body (a static box/sphere makes a fixed pivot)",
                            joint.name, body.name
                        ),
                    );
                }
            }
        }
        if joint
            .anchor_a_m
            .iter()
            .chain(joint.anchor_b_m.iter())
            .any(|c| !c.is_finite() || c.abs() > MAX_RIGID_JOINT_LENGTH_M)
        {
            bad(
                "rigid_joint_bad_anchor",
                format!(
                    "rigid joint '{}' has an anchor component that is non-finite or past \
                     {MAX_RIGID_JOINT_LENGTH_M} m: anchors are body-local points, and at \
                     extreme magnitudes the solver's anchor arithmetic overflows and the \
                     joint silently does nothing; set anchor_a_m and anchor_b_m to points \
                     on or near the bodies",
                    joint.name
                ),
            );
        }
        // World anchor separation (scene specs carry no initial
        // rotation, so world anchor = position + anchor): finite
        // fields can still overflow here (positions at ±1e308), and
        // a distance/rope joint whose anchors start coincident
        // captures a zero rest length the rigid crate refuses — both
        // validated clean and failed (or silently did nothing) at
        // run before adversarial cycle 6.
        if let (Some(a), Some(b)) = (body_a, body_b) {
            let pa = [
                a.position_m[0] + joint.anchor_a_m[0],
                a.position_m[1] + joint.anchor_a_m[1],
                a.position_m[2] + joint.anchor_a_m[2],
            ];
            let pb = [
                b.position_m[0] + joint.anchor_b_m[0],
                b.position_m[1] + joint.anchor_b_m[1],
                b.position_m[2] + joint.anchor_b_m[2],
            ];
            let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let separation = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if !separation.is_finite() {
                bad(
                    "rigid_joint_bad_anchor",
                    format!(
                        "rigid joint '{}' anchors are not a finite distance apart in the \
                         initial pose (body positions {:?} and {:?} with the stated \
                         anchors overflow f64): bring the bodies/anchors to scene scale",
                        joint.name, a.position_m, b.position_m
                    ),
                );
            } else if matches!(
                joint.kind,
                RigidJointKindSpec::Distance | RigidJointKindSpec::Rope
            ) && joint.rest_length_m.is_none()
                && joint.length_limits_m.is_none()
                && separation <= 0.0
            {
                bad(
                    "rigid_joint_bad_length",
                    format!(
                        "rigid joint '{}' is a {} joint whose anchors start coincident, \
                         so the captured rest length would be zero: state rest_length_m \
                         explicitly, or move an anchor",
                        joint.name,
                        match joint.kind {
                            RigidJointKindSpec::Distance => "distance",
                            _ => "rope",
                        }
                    ),
                );
            }
        }
        let kind_name = match joint.kind {
            RigidJointKindSpec::Ball => "ball",
            RigidJointKindSpec::Hinge => "hinge",
            RigidJointKindSpec::Fixed => "fixed",
            RigidJointKindSpec::Distance => "distance",
            RigidJointKindSpec::Rope => "rope",
            RigidJointKindSpec::Prismatic => "prismatic",
            RigidJointKindSpec::SixDof => "six_dof",
        };
        let hinge = joint.kind == RigidJointKindSpec::Hinge;
        let prismatic = joint.kind == RigidJointKindSpec::Prismatic;
        let six_dof = joint.kind == RigidJointKindSpec::SixDof;
        // Kinds stating a joint axis (hinge rotation / prismatic slide).
        let axis_kind = hinge || prismatic;
        let angular = matches!(
            joint.kind,
            RigidJointKindSpec::Hinge
                | RigidJointKindSpec::Fixed
                | RigidJointKindSpec::Prismatic
                | RigidJointKindSpec::SixDof
        );
        let length_kind = matches!(
            joint.kind,
            RigidJointKindSpec::Distance | RigidJointKindSpec::Rope
        );
        // Fields a kind does not use are refused, not ignored: a
        // stated limit that silently does nothing is a wrong answer
        // with a success label.
        let mut inapplicable: Vec<&str> = Vec::new();
        if !axis_kind && (joint.axis_a.is_some() || joint.axis_b.is_some()) {
            inapplicable.push("axis_a/axis_b");
        }
        if !prismatic && joint.slide_limits_m.is_some() {
            inapplicable.push("slide_limits_m");
        }
        if !prismatic && joint.slide_drive_target_m.is_some() {
            inapplicable.push("slide_drive_target_m");
        }
        if !prismatic && joint.slide_drive_compliance_m_per_n.is_some() {
            inapplicable.push("slide_drive_compliance_m_per_n");
        }
        if !six_dof && joint.linear_limits_m.is_some() {
            inapplicable.push("linear_limits_m");
        }
        if !six_dof && joint.angular_limits_rad.is_some() {
            inapplicable.push("angular_limits_rad");
        }
        if !six_dof && joint.linear_drive_target_m.is_some() {
            inapplicable.push("linear_drive_target_m");
        }
        if !six_dof && joint.linear_drive_compliance_m_per_n.is_some() {
            inapplicable.push("linear_drive_compliance_m_per_n");
        }
        if !six_dof && joint.angular_drive_target_rad.is_some() {
            inapplicable.push("angular_drive_target_rad");
        }
        if !six_dof && joint.angular_drive_compliance_rad_per_nm.is_some() {
            inapplicable.push("angular_drive_compliance_rad_per_nm");
        }
        // Friction caps apply only where a free sliding/rotating
        // motion exists for them to oppose.
        if !matches!(
            joint.kind,
            RigidJointKindSpec::Prismatic | RigidJointKindSpec::SixDof
        ) && joint.friction_force_n.is_some()
        {
            inapplicable.push("friction_force_n");
        }
        if !matches!(
            joint.kind,
            RigidJointKindSpec::Ball | RigidJointKindSpec::Hinge | RigidJointKindSpec::SixDof
        ) && joint.friction_torque_nm.is_some()
        {
            inapplicable.push("friction_torque_nm");
        }
        if !angular && joint.plastic_yield_torque_nm.is_some() {
            inapplicable.push("plastic_yield_torque_nm");
        }
        if !hinge && joint.angle_limits_rad.is_some() {
            inapplicable.push("angle_limits_rad");
        }
        if !hinge && joint.drive_target_angle_rad.is_some() {
            inapplicable.push("drive_target_angle_rad");
        }
        if !hinge && joint.drive_compliance_rad_per_nm.is_some() {
            inapplicable.push("drive_compliance_rad_per_nm");
        }
        if !length_kind && joint.rest_length_m.is_some() {
            inapplicable.push("rest_length_m");
        }
        if joint.kind != RigidJointKindSpec::Distance && joint.length_limits_m.is_some() {
            inapplicable.push("length_limits_m");
        }
        if !angular && joint.break_torque_nm.is_some() {
            inapplicable.push("break_torque_nm");
        }
        if !angular && joint.angular_compliance_rad_per_nm != 0.0 {
            inapplicable.push("angular_compliance_rad_per_nm");
        }
        if !inapplicable.is_empty() {
            bad(
                "rigid_joint_inapplicable_field",
                format!(
                    "rigid joint '{}' is a {kind_name} joint but states {}: that field does \
                     not apply to this kind and would be silently ignored; remove it or \
                     change the kind",
                    joint.name,
                    inapplicable.join(", ")
                ),
            );
        }
        if axis_kind {
            match joint.axis_a {
                None => bad(
                    "rigid_joint_missing_axis",
                    format!(
                        "rigid {kind_name} joint '{}' states no axis_a: it needs its axis in \
                         body A's local frame, e.g. [0.0, 0.0, 1.0]",
                        joint.name
                    ),
                ),
                Some(axis) => {
                    for (field, value) in
                        [("axis_a", Some(axis)), ("axis_b", joint.axis_b)]
                    {
                        if let Some(value) = value {
                            // Scale-free, like the plane normal check.
                            let max_abs =
                                value.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                            if !max_abs.is_finite() || max_abs <= 0.0 {
                                bad(
                                    "rigid_joint_bad_axis",
                                    format!(
                                        "rigid {kind_name} joint '{}' has {field} {value:?}: \
                                         set it to a non-zero finite direction",
                                        joint.name
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        if hinge {
            if let Some([min, max]) = joint.angle_limits_rad {
                if !min.is_finite()
                    || !max.is_finite()
                    || min > max
                    || min < -std::f64::consts::PI
                    || max > std::f64::consts::PI
                {
                    bad(
                        "rigid_joint_bad_angle_limits",
                        format!(
                            "rigid hinge joint '{}' has angle_limits_rad [{min}, {max}]: set \
                             finite limits with -π <= min <= max <= π (the hinge angle is \
                             measured from the initial pose and wraps at ±π)",
                            joint.name
                        ),
                    );
                }
            }
            match (
                joint.drive_target_angle_rad,
                joint.drive_compliance_rad_per_nm,
            ) {
                (Some(target), Some(compliance)) => {
                    if !target.is_finite() || target.abs() > std::f64::consts::PI {
                        bad(
                            "rigid_joint_bad_drive",
                            format!(
                                "rigid hinge joint '{}' has drive_target_angle_rad {target}: \
                                 set a finite target within [-π, π] from the initial pose",
                                joint.name
                            ),
                        );
                    }
                    if !compliance.is_finite()
                        || compliance <= 0.0
                        || compliance > MAX_RIGID_JOINT_COMPLIANCE
                    {
                        bad(
                            "rigid_joint_bad_drive",
                            format!(
                                "rigid hinge joint '{}' has drive_compliance_rad_per_nm \
                                 {compliance}: a drive is a torsional spring, so its \
                                 compliance must be positive, finite, and at most \
                                 {MAX_RIGID_JOINT_COMPLIANCE} (stiffness = 1/compliance); \
                                 a rigid snap to the target is not offered, and past the \
                                 cap α/dt² overflows and the drive silently does nothing",
                                joint.name
                            ),
                        );
                    }
                    // The rigid crate refuses a drive target outside
                    // the angle limits (drive and limit fight
                    // forever); preflight must too, or validate and
                    // run disagree (adversarial cycle 6).
                    if let Some([min, max]) = joint.angle_limits_rad {
                        if target.is_finite() && (target < min || target > max) {
                            bad(
                                "rigid_joint_bad_drive",
                                format!(
                                    "rigid hinge joint '{}' has drive_target_angle_rad \
                                     {target} outside its angle_limits_rad [{min}, {max}]: \
                                     the drive and the limit would fight forever; move the \
                                     target inside the limits or widen them",
                                    joint.name
                                ),
                            );
                        }
                    }
                }
                (Some(_), None) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid hinge joint '{}' states a drive target but no \
                         drive_compliance_rad_per_nm: state the drive stiffness as a \
                         positive compliance",
                        joint.name
                    ),
                ),
                (None, Some(_)) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid hinge joint '{}' states drive compliance but no \
                         drive_target_angle_rad: state both or neither",
                        joint.name
                    ),
                ),
                (None, None) => {}
            }
        }
        if let Some(rest) = joint.rest_length_m {
            if !rest.is_finite() || rest <= 0.0 || rest > MAX_RIGID_JOINT_LENGTH_M {
                bad(
                    "rigid_joint_bad_length",
                    format!(
                        "rigid joint '{}' has rest_length_m {rest}: set a positive finite \
                         length of at most {MAX_RIGID_JOINT_LENGTH_M} m, or omit it to \
                         capture the anchors' initial separation; past the cap the \
                         correction arithmetic overflows and the joint teleports or \
                         silently does nothing",
                        joint.name
                    ),
                );
            }
            if joint.length_limits_m.is_some() {
                bad(
                    "rigid_joint_bad_length",
                    format!(
                        "rigid joint '{}' states both rest_length_m and length_limits_m: \
                         state an equality rest length or a range, not both",
                        joint.name
                    ),
                );
            }
        }
        if let Some([min, max]) = joint.length_limits_m {
            if !min.is_finite()
                || !max.is_finite()
                || min < 0.0
                || min > max
                || max <= 0.0
                || max > MAX_RIGID_JOINT_LENGTH_M
            {
                bad(
                    "rigid_joint_bad_length",
                    format!(
                        "rigid joint '{}' has length_limits_m [{min}, {max}]: set finite \
                         limits with 0 <= min <= max <= {MAX_RIGID_JOINT_LENGTH_M} m and \
                         max > 0",
                        joint.name
                    ),
                );
            }
        }
        for (field, value) in [
            ("compliance_m_per_n", joint.compliance_m_per_n),
            (
                "angular_compliance_rad_per_nm",
                joint.angular_compliance_rad_per_nm,
            ),
        ] {
            if !value.is_finite() || value < 0.0 || value > MAX_RIGID_JOINT_COMPLIANCE {
                bad(
                    "rigid_joint_bad_compliance",
                    format!(
                        "rigid joint '{}' has {field} {value}: XPBD compliance is 1/stiffness, \
                         set it finite, >= 0, and at most {MAX_RIGID_JOINT_COMPLIANCE} \
                         (0 = rigid joint); past the cap α/dt² overflows and the joint \
                         silently does nothing while reporting force 0 — omit the joint \
                         if it should not constrain",
                        joint.name
                    ),
                );
            }
        }
        for (field, value) in [
            ("break_force_n", joint.break_force_n),
            ("break_torque_nm", joint.break_torque_nm),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value <= 0.0 {
                    bad(
                        "rigid_joint_bad_break_threshold",
                        format!(
                            "rigid joint '{}' has {field} {value}: set a positive finite \
                             threshold, or omit it for an unbreakable joint",
                            joint.name
                        ),
                    );
                }
            }
        }
        // Prismatic slide limits and drive (cycle 7), mirroring the
        // rigid crate: inverted/past-cap limits, a drive without
        // positive compliance, or a target outside the limits.
        if prismatic {
            if let Some([min, max]) = joint.slide_limits_m {
                if !min.is_finite()
                    || !max.is_finite()
                    || min > max
                    || min.abs() > MAX_RIGID_JOINT_LENGTH_M
                    || max.abs() > MAX_RIGID_JOINT_LENGTH_M
                {
                    bad(
                        "rigid_joint_bad_slide_limits",
                        format!(
                            "rigid prismatic joint '{}' has slide_limits_m [{min}, {max}]: \
                             set finite limits with min <= max, each within \
                             ±{MAX_RIGID_JOINT_LENGTH_M} m of the initial slide position",
                            joint.name
                        ),
                    );
                }
            }
            match (
                joint.slide_drive_target_m,
                joint.slide_drive_compliance_m_per_n,
            ) {
                (Some(target), Some(compliance)) => {
                    if !target.is_finite() || target.abs() > MAX_RIGID_JOINT_LENGTH_M {
                        bad(
                            "rigid_joint_bad_drive",
                            format!(
                                "rigid prismatic joint '{}' has slide_drive_target_m \
                                 {target}: set a finite target within \
                                 ±{MAX_RIGID_JOINT_LENGTH_M} m of the initial slide position",
                                joint.name
                            ),
                        );
                    }
                    if !compliance.is_finite()
                        || compliance <= 0.0
                        || compliance > MAX_RIGID_JOINT_COMPLIANCE
                    {
                        bad(
                            "rigid_joint_bad_drive",
                            format!(
                                "rigid prismatic joint '{}' has \
                                 slide_drive_compliance_m_per_n {compliance}: a drive is \
                                 a spring, so its compliance must be positive, finite, \
                                 and at most {MAX_RIGID_JOINT_COMPLIANCE}",
                                joint.name
                            ),
                        );
                    }
                    if let Some([min, max]) = joint.slide_limits_m {
                        if target.is_finite() && (target < min || target > max) {
                            bad(
                                "rigid_joint_bad_drive",
                                format!(
                                    "rigid prismatic joint '{}' has slide_drive_target_m \
                                     {target} outside its slide_limits_m [{min}, {max}]: \
                                     the drive and the end stop would fight forever",
                                    joint.name
                                ),
                            );
                        }
                    }
                }
                (Some(_), None) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid prismatic joint '{}' states a slide drive target but no \
                         slide_drive_compliance_m_per_n: state the drive stiffness as a \
                         positive compliance",
                        joint.name
                    ),
                ),
                (None, Some(_)) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid prismatic joint '{}' states slide drive compliance but no \
                         slide_drive_target_m: state both or neither",
                        joint.name
                    ),
                ),
                (None, None) => {}
            }
        }
        // Six-DOF per-axis limits and drives (cycle 7), mirroring
        // the rigid crate. A null axis is locked; a drive component
        // on a locked axis must be 0.
        if six_dof {
            if let Some(limits) = joint.linear_limits_m {
                for (axis, limit) in limits.iter().enumerate() {
                    if let Some([min, max]) = limit {
                        if !min.is_finite()
                            || !max.is_finite()
                            || min > max
                            || min.abs() > MAX_RIGID_JOINT_LENGTH_M
                            || max.abs() > MAX_RIGID_JOINT_LENGTH_M
                        {
                            bad(
                                "rigid_joint_bad_linear_limits",
                                format!(
                                    "rigid six_dof joint '{}' has linear_limits_m[{axis}] \
                                     [{min}, {max}]: set finite limits with min <= max, \
                                     each within ±{MAX_RIGID_JOINT_LENGTH_M} m, or null \
                                     for a locked axis",
                                    joint.name
                                ),
                            );
                        }
                    }
                }
            }
            if let Some(limits) = joint.angular_limits_rad {
                for (axis, limit) in limits.iter().enumerate() {
                    if let Some([min, max]) = limit {
                        if !min.is_finite()
                            || !max.is_finite()
                            || min > max
                            || *min < -std::f64::consts::PI
                            || *max > std::f64::consts::PI
                        {
                            bad(
                                "rigid_joint_bad_angular_limits",
                                format!(
                                    "rigid six_dof joint '{}' has \
                                     angular_limits_rad[{axis}] [{min}, {max}]: set \
                                     finite limits with -π <= min <= max <= π, or null \
                                     for a locked axis",
                                    joint.name
                                ),
                            );
                        }
                    }
                }
            }
            // (target, compliance, limits, names...) for both drives.
            let linear_locked = |axis: usize| {
                joint
                    .linear_limits_m
                    .map(|limits| limits[axis].is_none())
                    .unwrap_or(true)
            };
            let angular_locked = |axis: usize| {
                joint
                    .angular_limits_rad
                    .map(|limits| limits[axis].is_none())
                    .unwrap_or(true)
            };
            match (
                joint.linear_drive_target_m,
                joint.linear_drive_compliance_m_per_n,
            ) {
                (Some(target), Some(compliance)) => {
                    for axis in 0..3 {
                        let component = target[axis];
                        if !component.is_finite()
                            || component.abs() > MAX_RIGID_JOINT_LENGTH_M
                        {
                            bad(
                                "rigid_joint_bad_drive",
                                format!(
                                    "rigid six_dof joint '{}' has \
                                     linear_drive_target_m[{axis}] {component}: set a \
                                     finite target within ±{MAX_RIGID_JOINT_LENGTH_M} m",
                                    joint.name
                                ),
                            );
                        }
                        if linear_locked(axis) && component != 0.0 {
                            bad(
                                "rigid_joint_bad_drive",
                                format!(
                                    "rigid six_dof joint '{}' drives linear axis {axis} \
                                     to {component} m but that axis is locked (null \
                                     limit): state a limit range for the axis or set \
                                     the drive component to 0",
                                    joint.name
                                ),
                            );
                        }
                        if let Some(Some([min, max])) =
                            joint.linear_limits_m.map(|limits| limits[axis])
                        {
                            if component.is_finite() && (component < min || component > max) {
                                bad(
                                    "rigid_joint_bad_drive",
                                    format!(
                                        "rigid six_dof joint '{}' has \
                                         linear_drive_target_m[{axis}] {component} \
                                         outside its limits [{min}, {max}]: the drive \
                                         and the limit would fight forever",
                                        joint.name
                                    ),
                                );
                            }
                        }
                    }
                    if !compliance.is_finite()
                        || compliance <= 0.0
                        || compliance > MAX_RIGID_JOINT_COMPLIANCE
                    {
                        bad(
                            "rigid_joint_bad_drive",
                            format!(
                                "rigid six_dof joint '{}' has \
                                 linear_drive_compliance_m_per_n {compliance}: a drive \
                                 is a spring, so its compliance must be positive, \
                                 finite, and at most {MAX_RIGID_JOINT_COMPLIANCE}",
                                joint.name
                            ),
                        );
                    }
                }
                (Some(_), None) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid six_dof joint '{}' states a linear drive target but no \
                         linear_drive_compliance_m_per_n: state both or neither",
                        joint.name
                    ),
                ),
                (None, Some(_)) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid six_dof joint '{}' states linear drive compliance but no \
                         linear_drive_target_m: state both or neither",
                        joint.name
                    ),
                ),
                (None, None) => {}
            }
            match (
                joint.angular_drive_target_rad,
                joint.angular_drive_compliance_rad_per_nm,
            ) {
                (Some(target), Some(compliance)) => {
                    for axis in 0..3 {
                        let component = target[axis];
                        if !component.is_finite()
                            || component.abs() > std::f64::consts::PI
                        {
                            bad(
                                "rigid_joint_bad_drive",
                                format!(
                                    "rigid six_dof joint '{}' has \
                                     angular_drive_target_rad[{axis}] {component}: set \
                                     a finite target within [-π, π]",
                                    joint.name
                                ),
                            );
                        }
                        if angular_locked(axis) && component != 0.0 {
                            bad(
                                "rigid_joint_bad_drive",
                                format!(
                                    "rigid six_dof joint '{}' drives angular axis \
                                     {axis} to {component} rad but that axis is locked \
                                     (null limit): state a limit range for the axis or \
                                     set the drive component to 0",
                                    joint.name
                                ),
                            );
                        }
                        if let Some(Some([min, max])) =
                            joint.angular_limits_rad.map(|limits| limits[axis])
                        {
                            if component.is_finite() && (component < min || component > max) {
                                bad(
                                    "rigid_joint_bad_drive",
                                    format!(
                                        "rigid six_dof joint '{}' has \
                                         angular_drive_target_rad[{axis}] {component} \
                                         outside its limits [{min}, {max}]: the drive \
                                         and the limit would fight forever",
                                        joint.name
                                    ),
                                );
                            }
                        }
                    }
                    if !compliance.is_finite()
                        || compliance <= 0.0
                        || compliance > MAX_RIGID_JOINT_COMPLIANCE
                    {
                        bad(
                            "rigid_joint_bad_drive",
                            format!(
                                "rigid six_dof joint '{}' has \
                                 angular_drive_compliance_rad_per_nm {compliance}: a \
                                 drive is a torsional spring, so its compliance must \
                                 be positive, finite, and at most \
                                 {MAX_RIGID_JOINT_COMPLIANCE}",
                                joint.name
                            ),
                        );
                    }
                }
                (Some(_), None) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid six_dof joint '{}' states an angular drive target but no \
                         angular_drive_compliance_rad_per_nm: state both or neither",
                        joint.name
                    ),
                ),
                (None, Some(_)) => bad(
                    "rigid_joint_bad_drive",
                    format!(
                        "rigid six_dof joint '{}' states angular drive compliance but no \
                         angular_drive_target_rad: state both or neither",
                        joint.name
                    ),
                ),
                (None, None) => {}
            }
            // Friction on a six_dof joint needs a free axis to act
            // on; with every axis locked it would silently do
            // nothing.
            let any_free_linear = (0..3).any(|axis| !linear_locked(axis));
            let any_free_angular = (0..3).any(|axis| !angular_locked(axis));
            if joint.friction_force_n.is_some() && !any_free_linear {
                bad(
                    "rigid_joint_bad_friction",
                    format!(
                        "rigid six_dof joint '{}' states friction_force_n but every \
                         linear axis is locked: friction needs a free sliding axis; \
                         state a linear limit range or remove the friction",
                        joint.name
                    ),
                );
            }
            if joint.friction_torque_nm.is_some() && !any_free_angular {
                bad(
                    "rigid_joint_bad_friction",
                    format!(
                        "rigid six_dof joint '{}' states friction_torque_nm but every \
                         angular axis is locked: friction needs a free rotating \
                         axis; state an angular limit range or remove the friction",
                        joint.name
                    ),
                );
            }
        }
        // Joint friction caps and plastic yield thresholds (cycle
        // 7): finite and positive (friction may be stated 0 = none);
        // plasticity needs the elastic compliance that defines the
        // excess deformation, or the permanent shift has no scale.
        for (field, value) in [
            ("friction_force_n", joint.friction_force_n),
            ("friction_torque_nm", joint.friction_torque_nm),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value < 0.0 {
                    bad(
                        "rigid_joint_bad_friction",
                        format!(
                            "rigid joint '{}' has {field} {value}: set a finite Coulomb \
                             cap >= 0, or omit it for a frictionless joint",
                            joint.name
                        ),
                    );
                }
            }
        }
        if let Some(yield_force) = joint.plastic_yield_force_n {
            if !yield_force.is_finite() || yield_force <= 0.0 {
                bad(
                    "rigid_joint_bad_plasticity",
                    format!(
                        "rigid joint '{}' has plastic_yield_force_n {yield_force}: set a \
                         positive finite yield force, or omit it for an elastic joint",
                        joint.name
                    ),
                );
            } else if joint.compliance_m_per_n <= 0.0 {
                bad(
                    "rigid_joint_bad_plasticity",
                    format!(
                        "rigid joint '{}' states plastic_yield_force_n but no positive \
                         compliance_m_per_n: the permanent shift is the excess force \
                         times the elastic compliance, so state the mount stiffness \
                         as a positive compliance",
                        joint.name
                    ),
                );
            }
        }
        if let Some(yield_torque) = joint.plastic_yield_torque_nm {
            if !yield_torque.is_finite() || yield_torque <= 0.0 {
                bad(
                    "rigid_joint_bad_plasticity",
                    format!(
                        "rigid joint '{}' has plastic_yield_torque_nm {yield_torque}: set \
                         a positive finite yield torque, or omit it for an elastic joint",
                        joint.name
                    ),
                );
            } else if joint.angular_compliance_rad_per_nm <= 0.0 {
                bad(
                    "rigid_joint_bad_plasticity",
                    format!(
                        "rigid joint '{}' states plastic_yield_torque_nm but no positive \
                         angular_compliance_rad_per_nm: the permanent shift is the \
                         excess torque times the elastic angular compliance, so \
                         state it positive",
                        joint.name
                    ),
                );
            }
        }
    }
}


/// Numeric ranges for every aircraft component, mirroring the CAD
/// builders' validation (`blackbird-cad` cannot be depended on here,
/// so the bounds are repeated; the builders still refuse, this only
/// moves the refusal into `scene validate`). Before this, a negative
/// fuselage, an inner radius larger than the outer, or a negative
/// propeller rpm validated clean and either failed late in the solve
/// or was silently ignored by a solver that never reads the component
/// (adversarial cycle 4).
fn check_aircraft_component_numbers(
    scene: &CaseScene,
    blockers: &mut Vec<PreflightIssue>,
    warnings: &mut Vec<PreflightIssue>,
) {
    let Some(aircraft) = &scene.aircraft else {
        return;
    };
    let bad = |blockers: &mut Vec<PreflightIssue>, component: &str, detail: String| {
        blockers.push(PreflightIssue {
            code: "bad_aircraft_component".to_string(),
            message: format!(
                "aircraft component '{component}' {detail}: set it to the positive finite \
                 value the CAD builder requires"
            ),
        });
    };
    let positive = |blockers: &mut Vec<PreflightIssue>, component: &str, field: &str, v: f64| {
        if !v.is_finite() || v <= 0.0 {
            bad(blockers, component, format!("{field} is {v}"));
        }
    };
    // Tessellation counts size CAD allocations (stations x points
    // vertices); unbounded they are the cycle-4 abort class again.
    let bounded = |blockers: &mut Vec<PreflightIssue>, component: &str, field: &str, v: usize| {
        if v > MAX_COMPONENT_TESSELLATION {
            bad(
                blockers,
                component,
                format!(
                    "{field} is {v}, past the {MAX_COMPONENT_TESSELLATION} tessellation \
                     budget the CAD builders allocate from"
                ),
            );
        }
    };
    let mut wing_names: Vec<&str> = Vec::new();
    for component in &aircraft.components {
        match &component.params {
            ComponentParams::Wing { .. } => wing_names.push(component.name.as_str()),
            ComponentParams::Fuselage {
                length_m,
                max_radius_m,
                axial_stations,
                radial_points,
            } => {
                positive(blockers, &component.name, "length_m", *length_m);
                positive(blockers, &component.name, "max_radius_m", *max_radius_m);
                if *axial_stations < 4 {
                    bad(
                        blockers,
                        &component.name,
                        format!("axial_stations is {axial_stations}, needs at least 4"),
                    );
                }
                if *radial_points < 6 {
                    bad(
                        blockers,
                        &component.name,
                        format!("radial_points is {radial_points}, needs at least 6"),
                    );
                }
                bounded(blockers, &component.name, "axial_stations", *axial_stations);
                bounded(blockers, &component.name, "radial_points", *radial_points);
            }
            ComponentParams::Nacelle {
                length_m,
                outer_radius_m,
                inner_radius_m,
                axial_stations,
                radial_points,
                position: _,
            } => {
                positive(blockers, &component.name, "length_m", *length_m);
                positive(blockers, &component.name, "outer_radius_m", *outer_radius_m);
                positive(blockers, &component.name, "inner_radius_m", *inner_radius_m);
                if inner_radius_m >= outer_radius_m {
                    bad(
                        blockers,
                        &component.name,
                        format!(
                            "inner_radius_m {inner_radius_m} must be smaller than \
                             outer_radius_m {outer_radius_m}"
                        ),
                    );
                }
                if *axial_stations < 2 {
                    bad(
                        blockers,
                        &component.name,
                        format!("axial_stations is {axial_stations}, needs at least 2"),
                    );
                }
                if *radial_points < 6 {
                    bad(
                        blockers,
                        &component.name,
                        format!("radial_points is {radial_points}, needs at least 6"),
                    );
                }
                bounded(blockers, &component.name, "axial_stations", *axial_stations);
                bounded(blockers, &component.name, "radial_points", *radial_points);
            }
            ComponentParams::Engine {
                engine_kind,
                housing,
                propeller,
                jet,
                ..
            } => {
                positive(blockers, &component.name, "housing.length_m", housing.length_m);
                positive(
                    blockers,
                    &component.name,
                    "housing.outer_radius_m",
                    housing.outer_radius_m,
                );
                positive(
                    blockers,
                    &component.name,
                    "housing.inner_radius_m",
                    housing.inner_radius_m,
                );
                if housing.inner_radius_m >= housing.outer_radius_m {
                    bad(
                        blockers,
                        &component.name,
                        format!(
                            "housing.inner_radius_m {} must be smaller than \
                             housing.outer_radius_m {}",
                            housing.inner_radius_m, housing.outer_radius_m
                        ),
                    );
                }
                bounded(
                    blockers,
                    &component.name,
                    "housing.axial_stations",
                    housing.axial_stations,
                );
                bounded(
                    blockers,
                    &component.name,
                    "housing.radial_points",
                    housing.radial_points,
                );
                match engine_kind {
                    EngineKind::Propeller => {
                        if let Some(prop) = propeller {
                            positive(blockers, &component.name, "propeller.radius_m", prop.radius_m);
                            positive(blockers, &component.name, "propeller.rpm", prop.rpm);
                            positive(blockers, &component.name, "propeller.chord_m", prop.chord_m);
                            bounded(
                                blockers,
                                &component.name,
                                "propeller.num_blades",
                                prop.num_blades,
                            );
                            if prop.num_blades == 0 {
                                bad(
                                    blockers,
                                    &component.name,
                                    "propeller.num_blades is 0".to_string(),
                                );
                            }
                            if !prop.hub_radius_m.is_finite()
                                || prop.hub_radius_m < 0.0
                                || prop.hub_radius_m >= prop.radius_m
                            {
                                bad(
                                    blockers,
                                    &component.name,
                                    format!(
                                        "propeller.hub_radius_m {} must be finite, >= 0 and \
                                         smaller than radius_m {}",
                                        prop.hub_radius_m, prop.radius_m
                                    ),
                                );
                            }
                            if !prop.pitch_deg_at_75pct.is_finite()
                                || !(0.0..90.0).contains(&prop.pitch_deg_at_75pct)
                            {
                                bad(
                                    blockers,
                                    &component.name,
                                    format!(
                                        "propeller.pitch_deg_at_75pct {} must be in (0, 90)",
                                        prop.pitch_deg_at_75pct
                                    ),
                                );
                            }
                        }
                    }
                    EngineKind::Jet => {
                        if let Some(jet) = jet {
                            positive(blockers, &component.name, "jet.thrust_n", jet.thrust_n);
                            positive(
                                blockers,
                                &component.name,
                                "jet.exhaust_velocity_m_s",
                                jet.exhaust_velocity_m_s,
                            );
                        }
                    }
                }
            }
        }
    }
    // Only the first wing is solved; extra wings were silently dropped.
    if wing_names.len() > 1
        && matches!(
            scene.solver,
            SolverChoice::Vlm { .. } | SolverChoice::Propwash { .. }
        )
    {
        warnings.push(PreflightIssue {
            code: "aircraft_extra_wings_not_modelled".to_string(),
            message: format!(
                "solver '{}' solves the first wing component ('{}') only; the other wing \
                 components ({}) are not modelled, so the coefficients are the single-wing \
                 answer. Remove the extra wings, or solve each wing separately",
                scene.solver.name(),
                wing_names[0],
                wing_names[1..].join(", ")
            ),
        });
    }
    // Propwash consumption contract, mirrored from solvers::aircraft:
    // unswept flat wing + first engine a propeller. Each of these
    // validated clean and failed inside the run before this check.
    if matches!(scene.solver, SolverChoice::Propwash { .. }) {
        for component in &aircraft.components {
            if let ComponentParams::Wing {
                sweep_deg,
                dihedral_deg,
                ..
            } = &component.params
            {
                if *sweep_deg != 0.0 || *dihedral_deg != 0.0 {
                    blockers.push(PreflightIssue {
                        code: "propwash_wing_planform".to_string(),
                        message: format!(
                            "the propwash solver wraps an unswept, flat lattice and cannot \
                             consume aircraft wing '{}' sweep_deg {sweep_deg} / dihedral_deg \
                             {dihedral_deg}: remove them, or use the vlm solver, which \
                             solves a station list",
                            component.name
                        ),
                    });
                }
                break;
            }
        }
        let first_engine = aircraft
            .components
            .iter()
            .find(|c| matches!(c.params, ComponentParams::Engine { .. }));
        match first_engine {
            None => blockers.push(PreflightIssue {
                code: "propwash_no_propeller_engine".to_string(),
                message: format!(
                    "propwash with aircraft '{}' needs a propeller engine component: add an \
                     engine with engine_kind propeller, or use the vlm solver",
                    aircraft.name
                ),
            }),
            Some(engine) => {
                if let ComponentParams::Engine { engine_kind, .. } = &engine.params {
                    if *engine_kind == EngineKind::Jet {
                        blockers.push(PreflightIssue {
                            code: "propwash_no_propeller_engine".to_string(),
                            message: format!(
                                "propwash needs a propeller engine: first engine '{}' in \
                                 aircraft '{}' is a jet (jet thrust is recorded data only; \
                                 there is no jet propwash solver). Make it a propeller \
                                 engine, or use the vlm solver",
                                engine.name, aircraft.name
                            ),
                        });
                    }
                }
            }
        }
    }
}

/// A preflight check contributed by an extension.
///
/// `blackbird-core` defines the extension point; `blackbird-ext-host`
/// implements it. A hook may only add issues — never remove one — which is
/// what keeps the sealed blockers (`bad_reynolds`, `bad_mach`,
/// `bad_alpha`, the grid/terrain/rigid budgets) out of reach: the merge in
/// [`preflight_with_extensions`] starts from the core report and appends.
///
/// A hook is called once per validation, on the parsed scene, with no
/// access to the filesystem. It answers a [`PreflightReport`] of its own so
/// a mod can distinguish a blocker from a warning by the list it fills.
pub trait PreflightHook {
    /// Short name of the extension that owns this hook, for messages.
    fn owner(&self) -> &str;

    /// The issues this hook finds. Blockers in `blockers`, the rest in
    /// `warnings`; `summary` and `ok` on the returned report are ignored,
    /// because the merged report owns those.
    fn check(&self, scene: &CaseScene) -> PreflightReport;
}

/// Inspect a parsed scene and report blockers, warnings, and a plain-words summary.
pub fn preflight(scene: &CaseScene) -> PreflightReport {
    preflight_with_extensions(scene, &[])
}

/// [`preflight`], plus the checks contributed by `ext_hooks`.
///
/// The core checks run first and unchanged. Each hook's issues are then
/// appended, tagged with the hook's owner so a reader can tell a core
/// blocker from a mod's. Merging is additive only: a hook cannot suppress a
/// core blocker, and an empty hook list produces exactly [`preflight`]'s
/// report.
///
/// A hook whose `check` panics is not a licence to pass: the panic is
/// caught and turned into a `preflight_hook_failed` blocker naming the
/// owner, so a broken mod stops the run instead of silently checking
/// nothing.
pub fn preflight_with_extensions(scene: &CaseScene, ext_hooks: &[&dyn PreflightHook]) -> PreflightReport {
    let mut report = preflight_core(scene);
    if ext_hooks.is_empty() {
        return report;
    }
    for hook in ext_hooks {
        let owner = hook.owner().to_string();
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hook.check(scene)));
        match ran {
            Ok(extra) => {
                for issue in extra.blockers {
                    report.blockers.push(PreflightIssue {
                        code: issue.code,
                        message: format!("[extension {owner}] {}", issue.message),
                    });
                }
                for issue in extra.warnings {
                    report.warnings.push(PreflightIssue {
                        code: issue.code,
                        message: format!("[extension {owner}] {}", issue.message),
                    });
                }
            }
            Err(_) => report.blockers.push(PreflightIssue {
                code: "preflight_hook_failed".to_string(),
                message: format!(
                    "extension `{owner}` panicked while checking this scene, so its checks did \
                     not run: fix or unload the extension (`blackbird ext unload {owner}`) — a \
                     validation that could not run is not a validation that passed"
                ),
            }),
        }
    }
    report.ok = report.blockers.is_empty();
    if !ext_hooks.is_empty() {
        report.summary = format!(
            "{} ({} extension check group(s) also ran)",
            report.summary,
            ext_hooks.len()
        );
    }
    report
}

/// The core checks, with no extension involved.
fn preflight_core(scene: &CaseScene) -> PreflightReport {
    let mut blockers = Vec::new();
    let mut warnings = Vec::new();

    if scene.solver.is_panel_2d() && scene.airfoil.is_none() {
        blockers.push(PreflightIssue {
            code: "missing_airfoil".to_string(),
            message: "panel_2d needs an airfoil: add airfoil {\"kind\": \"naca4\", \"code\": \"0012\"} to the scene".to_string(),
        });
    }

    if let SolverChoice::Rigid { rigid } = &scene.solver {
        check_rigid(rigid, &mut blockers, &mut warnings);
    }

    // Extension contract (Mods.md §3.2). The core cannot validate a mod's
    // own `params` — that schema belongs to the extension — but it can and
    // does refuse a scene that names nothing, or names an id no extension
    // could hold (`deny_unknown_fields` stays on the enclosing enum, so a
    // typo in `extension` is still caught).
    if let SolverChoice::Extension {
        extension,
        capability,
        ..
    } = &scene.solver
    {
        if extension.trim().is_empty() {
            blockers.push(PreflightIssue {
                code: "bad_extension_solver".to_string(),
                message: "solver.extension is empty: name the extension that provides this \
                          solver, for example {\"kind\": \"extension\", \"extension\": \
                          \"user.plasma_vlm\"}"
                    .to_string(),
            });
        } else if !extension.contains('.') {
            blockers.push(PreflightIssue {
                code: "bad_extension_solver".to_string(),
                message: format!(
                    "solver.extension `{extension}` is not namespaced: an extension id is \
                     `<namespace>.<name>` (`builtin.*` is reserved), for example \
                     `user.plasma_vlm`"
                ),
            });
        }
        if let Some(cap) = capability {
            if cap.trim().is_empty() {
                blockers.push(PreflightIssue {
                    code: "bad_extension_solver".to_string(),
                    message: "solver.capability is present but empty: omit it to use the \
                              extension's default solver capability, or name one"
                        .to_string(),
                });
            }
        }
    }

    // A pinned extension is a requirement, so a malformed pin is a blocker
    // rather than a note. Whether the pinned id is *loaded* is a host
    // question and is answered by `run` (it refuses by name); preflight has
    // no registry and must not pretend it checked that.
    for pin in &scene.extensions {
        if let Err(e) = pin.validate() {
            blockers.push(PreflightIssue {
                code: "bad_extension_pin".to_string(),
                message: format!("{e}"),
            });
        }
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

    // The assembly's own structural validation (names, uniqueness,
    // kind/params match, engine number blocks) plus the wing numbers
    // the lattice consumes. Neither used to run here: a duplicate
    // component name, a negative span, or span_stations=100000 all
    // validated clean -- the last then aborted the process trying to
    // allocate a 1.28 TB dense system (adversarial cycle 4).
    if let Some(aircraft) = &scene.aircraft {
        if let Err(e) = aircraft.validate() {
            blockers.push(PreflightIssue {
                code: "bad_aircraft_assembly".to_string(),
                message: format!(
                    "aircraft assembly '{}' is not structurally valid: {e}; fix the named \
                     component in aircraft.components",
                    aircraft.name
                ),
            });
        }
        for component in &aircraft.components {
            if let ComponentParams::Wing {
                span_m,
                root_chord_m,
                tip_chord_m,
                thickness_ratio,
                span_stations,
                chord_points,
                sweep_deg,
                dihedral_deg,
            } = &component.params
            {
                for (field, value) in [
                    ("span_m", *span_m),
                    ("root_chord_m", *root_chord_m),
                    ("tip_chord_m", *tip_chord_m),
                ] {
                    if !value.is_finite() || value <= 0.0 || value > MAX_WING_DIMENSION_M {
                        blockers.push(PreflightIssue {
                            code: "bad_aircraft_wing".to_string(),
                            message: format!(
                                "aircraft wing '{}' {field} is {value}: set it to a positive \
                                 finite number of metres, at most {MAX_WING_DIMENSION_M} \
                                 (past that the reference area overflows and coefficients \
                                 serialize as nulls)",
                                component.name
                            ),
                        });
                    }
                }
                // Mirrors the CAD wing builder's band, so validate
                // agrees with `aircraft build` as well as the solve.
                if !(0.02..=0.40).contains(thickness_ratio) {
                    blockers.push(PreflightIssue {
                        code: "bad_aircraft_wing".to_string(),
                        message: format!(
                            "aircraft wing '{}' thickness_ratio is {thickness_ratio}: the \
                             CAD loft requires 0.02..=0.40",
                            component.name
                        ),
                    });
                }
                // span_stations is the VLM n_span and the lattice uses
                // 4 chord panels (solvers::aircraft), so the dense
                // panel count is span_stations * 4.
                if *span_stations < 2
                    || span_stations.checked_mul(4).is_none_or(|n| n > MAX_VLM_PANELS)
                {
                    blockers.push(PreflightIssue {
                        code: "bad_aircraft_wing".to_string(),
                        message: format!(
                            "aircraft wing '{}' span_stations is {span_stations}: it is the \
                             VLM span panel count, so set it between 2 and {} \
                             ({MAX_VLM_PANELS} dense panels at 4 chord panels)",
                            component.name,
                            MAX_VLM_PANELS / 4
                        ),
                    });
                }
                if *chord_points < 4 || *chord_points > MAX_COMPONENT_TESSELLATION {
                    blockers.push(PreflightIssue {
                        code: "bad_aircraft_wing".to_string(),
                        message: format!(
                            "aircraft wing '{}' chord_points is {chord_points}: the CAD loft \
                             needs at least 4 section points and allocates from the count, \
                             so set it between 4 and {MAX_COMPONENT_TESSELLATION}",
                            component.name
                        ),
                    });
                }
                if matches!(scene.solver, SolverChoice::Vlm { .. }) {
                    check_wing_planform("vlm", *sweep_deg, *dihedral_deg, &mut blockers);
                }
            }
        }
    }

    check_aircraft_component_numbers(scene, &mut blockers, &mut warnings);

    // An engine `position` is the housing centre in aircraft coords
    // (see ComponentParams::Engine). Every consumer assumes finite
    // numbers -- the viewport skips a non-finite engine by name,
    // `aircraft build` refuses it, propwash's slipstream centre
    // validates finite -- so preflight refuses it too, by component
    // name, instead of letting `scene validate` bless a scene the
    // other paths reject. JSON cannot spell NaN, but a scene built
    // or edited programmatically can carry one.
    if let Some(aircraft) = &scene.aircraft {
        for component in &aircraft.components {
            if let ComponentParams::Nacelle { position: Some(position), .. } = &component.params {
                if !position.iter().all(|c| c.is_finite()) {
                    blockers.push(PreflightIssue {
                        code: "bad_nacelle_position".to_string(),
                        message: format!(
                            "nacelle '{}' position {position:?} is not finite: set all three \
                             components to finite metres in aircraft coords [x_fwd, y_span, z_up]",
                            component.name
                        ),
                    });
                }
            }
            if let ComponentParams::Engine { position, .. } = &component.params {
                if !position.iter().all(|c| c.is_finite()) {
                    blockers.push(PreflightIssue {
                        code: "bad_engine_position".to_string(),
                        message: format!(
                            "engine '{}' position {position:?} is not finite: position is the \
                             housing centre in aircraft coords [x_fwd, y_span, z_up] from the \
                             wing root quarter-chord; set all three components to finite metres",
                            component.name
                        ),
                    });
                }
            }
        }
    }

    // Propwash solves one slipstream: the first propeller engine. A
    // twin-engine assembly used to return that single-engine answer with
    // nothing saying the second engine was never modelled, so the lift
    // read as the twin's. The warning names the engine solved and the
    // engines left out; the run repeats both in the propwash result.
    if matches!(scene.solver, SolverChoice::Propwash { .. }) {
        if let Some(aircraft) = &scene.aircraft {
            let propeller_engines: Vec<&str> = aircraft
                .components
                .iter()
                .filter_map(|c| match &c.params {
                    ComponentParams::Engine {
                        engine_kind: EngineKind::Propeller,
                        ..
                    } => Some(c.name.as_str()),
                    _ => None,
                })
                .collect();
            if propeller_engines.len() > 1 {
                warnings.push(PreflightIssue {
                    code: "propwash_extra_propeller_engines".to_string(),
                    message: format!(
                        "propwash solves the slipstream of one propeller engine ('{}'); \
                         the other propeller engines ({}) are not modelled, so the lift \
                         is the single-engine answer, not the twin's. Remove the extra \
                         engines, or solve each engine's slipstream separately",
                        propeller_engines[0],
                        propeller_engines[1..].join(", ")
                    ),
                });
            }
        }
    }

    // What the solver does with the aircraft assembly, stated before
    // the run (adversarial cycles 4-5): vlm solves the first wing
    // only, propwash that wing plus the first propeller engine's
    // slipstream, and every other scene solver ignores the assembly
    // entirely. Fuselage/nacelle/engine interference, a jet's thrust,
    // and an engine placed a kilometre away all used to leave the
    // coefficients unchanged with no note anywhere in validate or
    // results, so a wing-only answer read as the aircraft's. Extra
    // wings and extra propeller engines keep their own codes above;
    // this names the rest. The run repeats the list in results as
    // `aircraft_not_modelled` / `aircraft_not_consumed`.
    if let Some(aircraft) = &scene.aircraft {
        let kind_name = |kind: ComponentKind| match kind {
            ComponentKind::Wing => "wing",
            ComponentKind::Fuselage => "fuselage",
            ComponentKind::Nacelle => "nacelle",
            ComponentKind::Engine => "engine",
        };
        match &scene.solver {
            SolverChoice::Vlm { .. } | SolverChoice::Propwash { .. } => {
                // Propeller engines under propwash are covered by
                // `propwash_extra_propeller_engines` above (first
                // modelled, extras named there), so they are not
                // named twice here.
                let unmodelled: Vec<String> = aircraft
                    .components
                    .iter()
                    .filter(|c| match &c.params {
                        ComponentParams::Wing { .. } => false,
                        ComponentParams::Engine {
                            engine_kind: EngineKind::Propeller,
                            ..
                        } if matches!(scene.solver, SolverChoice::Propwash { .. }) => false,
                        _ => true,
                    })
                    .map(|c| format!("'{}' ({})", c.name, kind_name(c.kind)))
                    .collect();
                if !unmodelled.is_empty() {
                    warnings.push(PreflightIssue {
                        code: "aircraft_components_not_modelled".to_string(),
                        message: format!(
                            "solver '{}' models {} only; these aircraft components are not \
                             modelled and do not change the coefficients: {}. Fuselage/\
                             nacelle/engine interference and jet thrust are not in this \
                             solve; the coefficients are the wing{} answer, not the whole \
                             aircraft's",
                            scene.solver.name(),
                            if matches!(scene.solver, SolverChoice::Propwash { .. }) {
                                "the first wing and the first propeller engine's slipstream"
                            } else {
                                "the first wing component"
                            },
                            unmodelled.join(", "),
                            if matches!(scene.solver, SolverChoice::Propwash { .. }) {
                                "-plus-one-slipstream"
                            } else {
                                "-only"
                            }
                        ),
                    });
                }
            }
            _ => {
                warnings.push(PreflightIssue {
                    code: "aircraft_not_consumed".to_string(),
                    message: format!(
                        "the case states aircraft assembly '{}' ({} components), but solver \
                         '{}' does not read it: the run is the no-aircraft answer. The \
                         solvers that consume an assembly are vlm (first wing) and \
                         propwash (first wing + first propeller engine)",
                        aircraft.name,
                        aircraft.components.len(),
                        scene.solver.name()
                    ),
                });
            }
        }
    }

    // Materials are consumed by `aircraft build` (mass from density x
    // built volume) and echoed by `mesh generate`; no scene solver
    // reads a material assignment or a component material, and
    // whether the named material exists is only checked where it is
    // consumed (the F12 contract). An unknown material therefore
    // validated and aero-ran clean with nothing saying so
    // (adversarial cycle 4). Name every assignment/material the run
    // will not consume; the run repeats it in results as
    // `materials_not_consumed`.
    {
        let mut named: Vec<String> = scene
            .material_assignments
            .iter()
            .map(|a| format!("assignment '{}' -> '{}'", a.selection, a.material))
            .collect();
        if let Some(aircraft) = &scene.aircraft {
            named.extend(aircraft.components.iter().filter_map(|c| {
                c.material
                    .as_ref()
                    .map(|m| format!("component '{}' material '{m}'", c.name))
            }));
        }
        if !named.is_empty() {
            warnings.push(PreflightIssue {
                code: "materials_not_consumed".to_string(),
                message: format!(
                    "solver '{}' does not consume materials, so these do not change the \
                     result and their names are not checked against the materials \
                     library by this run: {}. Materials are consumed by `aircraft \
                     build` (mass reporting), which is where an unknown material name \
                     fails",
                    scene.solver.name(),
                    named.join(", ")
                ),
            });
        }
    }

    // Resource budgets for the grids a scene sizes directly
    // (adversarial cycle 5): rans/lbm/unsteady at 100000^3 or 10^9
    // validated clean, then aborted allocating or ran effectively
    // forever — the cycle-4 VLM abort's siblings. Refuse by name at
    // validate, with the cap and the shipped-case scale.
    match &scene.solver {
        SolverChoice::Rans { rans } => {
            // Mirrors of the solver's own refusals, so validate and
            // run agree (each validated clean and failed in the run,
            // adversarial cycle 5).
            if !rans.reynolds.is_finite() || rans.reynolds <= 0.0 {
                blockers.push(PreflightIssue {
                    code: "bad_rans_input".to_string(),
                    message: format!(
                        "solver.rans.reynolds is {}: set a positive finite Reynolds number",
                        rans.reynolds
                    ),
                });
            }
            if !rans.freestream_u.is_finite() || rans.freestream_u <= 0.0 {
                blockers.push(PreflightIssue {
                    code: "bad_rans_input".to_string(),
                    message: format!(
                        "solver.rans.freestream_u is {}: set a positive finite freestream \
                         velocity in m/s",
                        rans.freestream_u
                    ),
                });
            }
            if !rans.first_height_m.is_finite() || rans.first_height_m <= 0.0 {
                blockers.push(PreflightIssue {
                    code: "bad_rans_input".to_string(),
                    message: format!(
                        "solver.rans.first_height_m is {}: set a positive finite first-cell \
                         height in metres",
                        rans.first_height_m
                    ),
                });
            }
            let cells = rans
                .nx
                .checked_mul(rans.ny)
                .and_then(|n| n.checked_mul(rans.nz));
            if rans.nx == 0
                || rans.ny == 0
                || rans.nz == 0
                || cells.is_none_or(|n| n > MAX_RANS_CELLS)
            {
                blockers.push(PreflightIssue {
                    code: "rans_grid_budget".to_string(),
                    message: format!(
                        "solver.rans grid {}x{}x{} is outside the structured-RANS budget: \
                         every dimension at least 1 and nx*ny*nz at most {MAX_RANS_CELLS} \
                         cells (the solver allocates its field arrays per cell; shipped \
                         cases use at most 24x12x6)",
                        rans.nx, rans.ny, rans.nz
                    ),
                });
            }
            if rans.iterations == 0 || rans.iterations > MAX_RANS_ITERATIONS {
                blockers.push(PreflightIssue {
                    code: "rans_iteration_budget".to_string(),
                    message: format!(
                        "solver.rans.iterations is {}: set it between 1 and \
                         {MAX_RANS_ITERATIONS} (shipped cases use at most a few thousand; \
                         use momentum_residual_tol with max_iterations to stop on \
                         convergence instead of stating an unbounded count)",
                        rans.iterations
                    ),
                });
            }
            if rans.max_iterations > MAX_RANS_ITERATIONS {
                blockers.push(PreflightIssue {
                    code: "rans_iteration_budget".to_string(),
                    message: format!(
                        "solver.rans.max_iterations is {}: the hard sweep cap is itself \
                         capped at {MAX_RANS_ITERATIONS}; set it at or below that, or 0 \
                         for no cap beyond iterations",
                        rans.max_iterations
                    ),
                });
            }
        }
        SolverChoice::Cht { cht } => {
            // Mirrors of the CHT solver's own refusals
            // (`solve_conjugate_heat_transfer`), so validate and run agree.
            for (field, value) in [
                ("wall_thickness_m", cht.wall_thickness_m),
                ("k_solid_w_mk", cht.k_solid_w_mk),
                ("h_conv_w_m2k", cht.h_conv_w_m2k),
                ("t_base_k", cht.t_base_k),
                ("t_fluid_inf_k", cht.t_fluid_inf_k),
            ] {
                if !value.is_finite() || value <= 0.0 {
                    blockers.push(PreflightIssue {
                        code: "bad_cht_input".to_string(),
                        message: format!(
                            "solver.cht.{field} is {value}: set a positive finite value"
                        ),
                    });
                }
            }
            if cht.n_solid_cells < 2 || cht.n_solid_cells > MAX_CHT_CELLS {
                blockers.push(PreflightIssue {
                    code: "cht_cell_budget".to_string(),
                    message: format!(
                        "solver.cht.n_solid_cells is {}: set it between 2 and \
                         {MAX_CHT_CELLS} (the dense-LU CHT solve needs an interface node \
                         and a base node, and its cost grows as n^3; shipped cases use \
                         tens of cells)",
                        cht.n_solid_cells
                    ),
                });
            }
        }
        SolverChoice::Structures { scene: struct_scene } => {
            // Core cannot parse a `StructScene` (that type lives in
            // `blackbird-structures`, which depends on core), so the one
            // check here is the payload's shape. The schema, mesh and
            // material checks are owned by `blackbird_structures::preflight`
            // and merged by `blackbird_solvers::preflight_scene`, which
            // `run_scene`, `blackbird scene validate` and the script host
            // all call. A non-object (null, a string, an array) is refused
            // here so an obviously malformed payload cannot look valid.
            if !struct_scene.is_object() {
                blockers.push(PreflightIssue {
                    code: "bad_structures_scene".to_string(),
                    message: "solver.scene (with solver.kind = \"structures\") must be a JSON \
                              object holding a blackbird-structures StructScene (schema_version, \
                              case_name, material, mesh, loads/BCs): set `solver.scene` to that \
                              object, or use `blackbird struct run` on a standalone structures scene"
                        .to_string(),
                });
            } else {
                warnings.push(PreflightIssue {
                    code: "operating_point_not_consumed".to_string(),
                    message: "solver 'structures' is a structural FEA solve: it does not read \
                              operating_point (angle of attack, Reynolds number, Mach, Ncrit). \
                              Those fields are part of the case-scene envelope and do not \
                              change the structural result; the structural material, mesh, \
                              loads and BCs live in solver.structures.scene"
                        .to_string(),
                });
            }
        }
        SolverChoice::LbmPoiseuilleCpu { lbm } => {
            // Omega outside (0, 2) is an unstable relaxation: it ran
            // and returned an oscillating non-Poiseuille profile with
            // no label (adversarial cycle 5).
            if !lbm.omega.is_finite() || lbm.omega <= 0.0 || lbm.omega >= 2.0 {
                blockers.push(PreflightIssue {
                    code: "bad_lbm_input".to_string(),
                    message: format!(
                        "solver.lbm_poiseuille_cpu.omega is {}: the D3Q19 relaxation must \
                         be in (0, 2) (1.0 is the shipped case); outside it the lattice \
                         is unstable, not a flow",
                        lbm.omega
                    ),
                });
            }
            if !lbm.body_fx.is_finite() {
                blockers.push(PreflightIssue {
                    code: "bad_lbm_input".to_string(),
                    message: format!(
                        "solver.lbm_poiseuille_cpu.body_fx is {}: set a finite body force",
                        lbm.body_fx
                    ),
                });
            }
            let cells = (lbm.nx as usize)
                .checked_mul(lbm.ny as usize)
                .and_then(|n| n.checked_mul(lbm.nz as usize));
            if lbm.nx == 0
                || lbm.ny == 0
                || lbm.nz == 0
                || cells.is_none_or(|n| n > MAX_LBM_CPU_CELLS)
                || lbm.steps == 0
                || lbm.steps > MAX_LBM_CPU_STEPS
            {
                blockers.push(PreflightIssue {
                    code: "lbm_grid_budget".to_string(),
                    message: format!(
                        "solver.lbm_poiseuille_cpu grid {}x{}x{} with {} steps is outside \
                         the CPU-LBM budget: every dimension at least 1, nx*ny*nz at most \
                         {MAX_LBM_CPU_CELLS} cells (two D3Q19 population buffers are \
                         allocated per cell) and steps between 1 and {MAX_LBM_CPU_STEPS} \
                         (the shipped case is 8x21x4, 1500 steps)",
                        lbm.nx, lbm.ny, lbm.nz, lbm.steps
                    ),
                });
            }
        }
        SolverChoice::Unsteady { unsteady } => {
            // Mirrors of UnsteadyPitchConfig::validate (validate/run
            // agreement, adversarial cycle 5).
            for (field, value, why) in [
                ("chord_m", unsteady.chord_m, "the chord sets the non-dimensional time step"),
                (
                    "freestream_m_s",
                    unsteady.freestream_m_s,
                    "the reduced frequency is relative to the freestream",
                ),
                (
                    "reduced_freq_k",
                    unsteady.reduced_freq_k,
                    "k = omega c / (2 V) is the pitching rate",
                ),
            ] {
                if !value.is_finite() || value <= 0.0 {
                    blockers.push(PreflightIssue {
                        code: "bad_unsteady_input".to_string(),
                        message: format!(
                            "solver.unsteady.{field} is {value}: set a positive finite \
                             value ({why})"
                        ),
                    });
                }
            }
            if !unsteady.mean_alpha_deg.is_finite() || !unsteady.amp_alpha_deg.is_finite() {
                blockers.push(PreflightIssue {
                    code: "bad_unsteady_input".to_string(),
                    message: format!(
                        "solver.unsteady mean_alpha_deg {} / amp_alpha_deg {}: set finite \
                         angles in degrees",
                        unsteady.mean_alpha_deg, unsteady.amp_alpha_deg
                    ),
                });
            }
            if !unsteady.static_stall_deg.is_finite()
                || !(0.0..90.0).contains(&unsteady.static_stall_deg)
            {
                blockers.push(PreflightIssue {
                    code: "bad_unsteady_input".to_string(),
                    message: format!(
                        "solver.unsteady.static_stall_deg is {}: set it in (0, 90) degrees \
                         (the Kirchhoff blend divides by it)",
                        unsteady.static_stall_deg
                    ),
                });
            }
            if unsteady.steps_per_cycle < 12 || unsteady.cycles == 0 {
                blockers.push(PreflightIssue {
                    code: "bad_unsteady_input".to_string(),
                    message: format!(
                        "solver.unsteady steps_per_cycle {} / cycles {}: steps_per_cycle \
                         needs at least 12 (the indicial states) and cycles at least 1",
                        unsteady.steps_per_cycle, unsteady.cycles
                    ),
                });
            }
            if unsteady
                .steps_per_cycle
                .checked_mul(unsteady.cycles)
                .is_none_or(|n| n > MAX_UNSTEADY_STEPS)
            {
                blockers.push(PreflightIssue {
                    code: "unsteady_step_budget".to_string(),
                    message: format!(
                        "solver.unsteady steps_per_cycle {} x cycles {} exceeds the \
                         {MAX_UNSTEADY_STEPS}-step budget (every step's sample is stored; \
                         the shipped case is 180x2): reduce steps_per_cycle or cycles",
                        unsteady.steps_per_cycle, unsteady.cycles
                    ),
                });
            }
        }
        _ => {}
    }

    // Adversarial cycle 8: a scene mesh spec and named selections are
    // consumed by `mesh generate` / `selection list`, never by a scene
    // solver. Validate used to say nothing, so a rigid run beside a
    // mesh spec and selections read as if both fed the solve. Warn by
    // name, like wind/terrain/aircraft/materials; the run results
    // carry the same notes (`mesh_not_consumed` /
    // `selections_not_consumed` in scene_run).
    if let Some(mesh) = &scene.mesh {
        warnings.push(PreflightIssue {
            code: "mesh_not_consumed".to_string(),
            message: format!(
                "the case states a mesh spec ({} physical group(s)), but solver '{}' \
                 does not read it: the run is the no-mesh-spec answer. The mesh spec \
                 is consumed by `mesh generate`, not by a scene solver",
                mesh.physical_groups.len(),
                scene.solver.name()
            ),
        });
    }
    if !scene.named_selections.is_empty() {
        warnings.push(PreflightIssue {
            code: "selections_not_consumed".to_string(),
            message: format!(
                "the case states {} named selection(s) ({}), but solver '{}' does not \
                 read them: they do not change the result. Selections are resolved \
                 by `selection list` and referenced by material assignments",
                scene.named_selections.len(),
                scene
                    .named_selections
                    .iter()
                    .map(|sel| sel.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                scene.solver.name()
            ),
        });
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
    // Inline wing geometry the lattice consumes, same agreement rule:
    // a negative span or a panel count past the dense budget must be
    // refused here, not inside (or by aborting) the solve.
    let inline_wing = match &scene.solver {
        SolverChoice::Vlm { wing } | SolverChoice::Propwash { wing, .. } => Some(wing),
        _ => None,
    };
    if let Some(wing) = inline_wing {
        if scene.aircraft.is_none() {
            for (field, value) in [
                ("span_m", wing.span_m),
                ("root_chord_m", wing.root_chord_m),
                ("tip_chord_m", wing.tip_chord_m),
            ] {
                if !value.is_finite() || value <= 0.0 || value > MAX_WING_DIMENSION_M {
                    blockers.push(PreflightIssue {
                        code: "bad_wing_geometry".to_string(),
                        message: format!(
                            "solver.{}.wing.{field} is {value}: set it to a positive finite \
                             number of metres, at most {MAX_WING_DIMENSION_M} (past that \
                             the reference area overflows and coefficients serialize as \
                             nulls)",
                            scene.solver.name()
                        ),
                    });
                }
            }
            if let Some(h) = wing.ground_height_m {
                if !h.is_finite() || h <= 0.0 {
                    blockers.push(PreflightIssue {
                        code: "bad_wing_geometry".to_string(),
                        message: format!(
                            "solver.{}.wing.ground_height_m is {h}: the mirror plane is \
                             singular at zero and meaningless below it; set a positive \
                             finite height, or remove the field for free air",
                            scene.solver.name()
                        ),
                    });
                }
            }
            if wing.n_span < 2
                || wing.n_chord < 1
                || wing
                    .n_span
                    .checked_mul(wing.n_chord)
                    .is_none_or(|n| n > MAX_VLM_PANELS)
            {
                blockers.push(PreflightIssue {
                    code: "bad_wing_geometry".to_string(),
                    message: format!(
                        "solver.{}.wing n_span {} x n_chord {} is outside the lattice \
                         budget: n_span >= 2, n_chord >= 1, and n_span*n_chord <= \
                         {MAX_VLM_PANELS} dense panels",
                        scene.solver.name(),
                        wing.n_span,
                        wing.n_chord
                    ),
                });
            }
        }
    }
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
                             (frozen gust as a per-station incidence; the mean wind's crosswind \
                             as a solved sideslip inside the lattice band, while its axial \
                             component only scales the forces)",
                            scene.solver.name()
                        ),
                    });
                }
                // The VLM solves the crosswind's sideslip, so a steady wind
                // that puts the wing outside the lattice's sideslip band must
                // stop the scene here, with the same `atan2(lateral, airspeed +
                // axial)` the solver uses (`scene_run::wind_effects`). One
                // authority for the band is the constant above; this only
                // moves its refusal to validate time.
                if matches!(scene.solver, SolverChoice::Vlm { .. }) {
                    if let Some((root_chord_m, tip_chord_m)) = vlm_wing_chords(scene) {
                        let mean_chord = 0.5 * (root_chord_m + tip_chord_m);
                        let re = scene.operating_point.reynolds_number;
                        if let Ok(atmosphere) = scene.atmosphere.evaluate() {
                            let nu = atmosphere.kinematic_viscosity_m2_s;
                            if re.is_finite()
                                && re > 0.0
                                && nu.is_finite()
                                && nu > 0.0
                                && mean_chord.is_finite()
                                && mean_chord > 0.0
                            {
                                let airspeed = re * nu / mean_chord;
                                if let Ok(wind_cfg) = spec.to_wind_config(airspeed) {
                                    let speed = wind_cfg.mean_speed_at(spec.flight_height_m);
                                    let theta = spec.direction_deg.to_radians();
                                    let axial = -speed * theta.cos();
                                    let lateral = -speed * theta.sin();
                                    let beta_deg =
                                        lateral.atan2(airspeed + axial).to_degrees();
                                    if beta_deg < WING_SIDESLIP_BAND_DEG.0
                                        || beta_deg > WING_SIDESLIP_BAND_DEG.1
                                    {
                                        blockers.push(PreflightIssue {
                                            code: "wing_sideslip_deg_outside_band".to_string(),
                                            message: format!(
                                                "wind direction {:.1} deg at {:.2} m/s ({:.2} m/s \
                                                 at the flight height) with airspeed {:.2} m/s \
                                                 asks the vlm lattice for {:.2} deg of sideslip, \
                                                 outside the {:.0}..{:.0} degree band the \
                                                 flat-panel lattice solves; reduce the crosswind \
                                                 speed, turn the wind more along the flight \
                                                 direction, or use a solver that does not model \
                                                 sideslip",
                                                spec.direction_deg,
                                                spec.mean_speed_m_s,
                                                speed,
                                                airspeed,
                                                beta_deg,
                                                WING_SIDESLIP_BAND_DEG.0,
                                                WING_SIDESLIP_BAND_DEG.1
                                            ),
                                        });
                                    }
                                }
                            }
                        }
                    }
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
            //
            // Only `vlm` reads the slope: it puts a per-station upwash on its
            // station lattice. `propwash` wraps the flat sheet, which has no
            // station list, so `scene_run` never calls the terrain incidence
            // for it - a propwash case over hills used to be told its solver
            // "reads its slope as a per-station upwash" while the run returned
            // the flat-ground answer. Propwash therefore takes the
            // `terrain_not_consumed` warning, like the other non-readers, and
            // no longer demands a flight height for hills it never flies.
            Ok(terrain) if spec.hill_amplitude_m.abs() > 0.0 => match &scene.solver {
                SolverChoice::Vlm { .. } => {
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
                | SolverChoice::Propwash { .. }
                | SolverChoice::Unsteady { .. }
                | SolverChoice::Rans { .. }
                | SolverChoice::Cht { .. }
                | SolverChoice::LbmPoiseuilleCpu { .. }
                | SolverChoice::GpuLbmBench { .. }
                | SolverChoice::Rigid { .. }
                | SolverChoice::Structures { .. }
                | SolverChoice::Extension { .. } => {
                    warnings.push(PreflightIssue {
                        code: "terrain_not_consumed".to_string(),
                        message: format!(
                            "the case names a terrain with {:.3} m hills, but solver '{}' does \
                             not read it: the run is the flat-ground answer; the solver that \
                             consumes terrain is vlm (orographic upwash from the \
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

    // Reynolds number far outside the band the aero solvers are
    // verified in: Re=1e-300 returned cd=4.9e150 beside
    // attached_flow=true with no label (adversarial cycle 5). A
    // warning, like the alpha band: the solve still runs.
    if matches!(
        scene.solver,
        SolverChoice::Panel2d
            | SolverChoice::Vlm { .. }
            | SolverChoice::Propwash { .. }
            | SolverChoice::Unsteady { .. }
    ) && op.reynolds_number.is_finite()
        && op.reynolds_number > 0.0
        && !(1.0e4..=1.0e8).contains(&op.reynolds_number)
    {
        warnings.push(PreflightIssue {
            code: "reynolds_outside_verified_band".to_string(),
            message: format!(
                "operating_point.reynolds_number is {:e}, outside the 1e4..1e8 band the \
                 aero solvers are verified in; the coefficients are the model's answer \
                 at that Reynolds number, not a verified one, and drag in particular \
                 can be absurd at the extremes",
                op.reynolds_number
            ),
        });
    }

    // An inline wing stated beside an aircraft assembly is silently
    // overridden by the assembly wing (only its ground_height_m is
    // still read, as the terrain flight height).
    if scene.aircraft.is_some() {
        if let Some(wing) = inline_wing {
            if *wing != crate::scene::WingConfig::default() {
                warnings.push(PreflightIssue {
                    code: "inline_wing_not_consumed".to_string(),
                    message: format!(
                        "the case states both an aircraft assembly and an inline \
                         solver.{}.wing: the assembly wing is solved and the inline \
                         wing geometry is ignored (only its ground_height_m is read, \
                         as the terrain flight height). Remove the inline wing, or \
                         remove the assembly to solve the inline wing",
                        scene.solver.name()
                    ),
                });
            }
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
    use crate::aircraft::ComponentParams;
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

    /// A crosswind the VLM can solve is admitted; one past the sideslip band is
    /// a blocker naming the field and the band before any solve runs.
    ///
    /// The VLM solves a scene's crosswind as `beta = atan2(lateral, airspeed +
    /// axial)` and refuses a `beta` outside `VLM_SIDESLIP_BAND_DEG` inside the
    /// solver. Without this blocker `scene validate` would admit a wind `run`
    /// then rejects - the disagreement this checker exists to prevent. The
    /// wing measured is the one the solve uses: the assembly's first wing when
    /// there is an assembly, otherwise the inline wing.
    #[test]
    fn a_crosswind_past_the_sideslip_band_is_a_blocker() {
        let scene = |wind: &str| -> CaseScene {
            let raw = format!(
                r#"{{"schema_version":"0.1.0","case_name":"sideslip",
                    "operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},
                    "solver":{{"kind":"vlm","wing":{{"span_m":6.0,"root_chord_m":1.0,
                    "tip_chord_m":1.0,"n_span":12,"n_chord":4}}}},"wind":{wind}}}"#
            );
            serde_json::from_str(&raw).unwrap()
        };

        // 5 m/s from +z on the ~14.6 m/s airspeed is about -18.9 deg: inside.
        let mild = scene(
            r#"{"mean_speed_m_s":5.0,"direction_deg":90.0,"flight_height_m":10.0}"#,
        );
        let report = preflight(&mild);
        assert!(report.blockers.is_empty(), "blockers: {:?}", report.blockers);
        assert!(!report.warnings.iter().any(|w| w.code.contains("sideslip")));

        // 100 m/s from +z is past -80 deg: refused by name and band.
        let strong = scene(
            r#"{"mean_speed_m_s":100.0,"direction_deg":90.0,"flight_height_m":10.0}"#,
        );
        let report = preflight(&strong);
        let blocker = report
            .blockers
            .iter()
            .find(|b| b.code == "wing_sideslip_deg_outside_band")
            .unwrap_or_else(|| panic!("expected sideslip blocker, got {:?}", report.blockers));
        println!("sideslip blocker: {}", blocker.message);
        assert!(blocker.message.contains("-30..30"), "{}", blocker.message);
        assert!(!report.ok);

        // A tailwind straight along the flight direction has zero lateral
        // component: no sideslip, however strong.
        let tail = scene(
            r#"{"mean_speed_m_s":100.0,"direction_deg":180.0,"flight_height_m":10.0}"#,
        );
        let report = preflight(&tail);
        assert!(
            !report
                .blockers
                .iter()
                .any(|b| b.code == "wing_sideslip_deg_outside_band"),
            "a pure tailwind has no sideslip: {:?}",
            report.blockers
        );

        // The assembly's wing chord is what the solver measures; the same
        // crosswind against the same 1 m chord must be blocked the same way
        // when the wing comes from the assembly.
        let assembled: CaseScene = serde_json::from_str(
            r#"{"schema_version":"0.1.0","case_name":"sideslip",
                "operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},
                "solver":{"kind":"vlm"},
                "aircraft":{"name":"trainer","components":[
                    {"name":"main_wing","kind":"wing","params":{"kind":"wing",
                     "span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,
                     "thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},
                "wind":{"mean_speed_m_s":200.0,"direction_deg":90.0,
                        "flight_height_m":10.0}}"#,
        )
        .unwrap();
        let report = preflight(&assembled);
        assert!(
            report
                .blockers
                .iter()
                .any(|b| b.code == "wing_sideslip_deg_outside_band"),
            "an assembly wing must be measured too: {:?}",
            report.blockers
        );
    }

    /// Propwash over hills used to be told its solver "reads its slope as a
    /// per-station upwash" while `scene_run` never calls the terrain incidence
    /// for the flat sheet, so the run was the flat-ground answer under a
    /// warning claiming consumption - and a hill case with no stated height was
    /// blocked by `terrain_without_flight_height` for a height no solve reads.
    /// Propwash now warns `terrain_not_consumed` like the other non-readers,
    /// and a VLM case over the same hills keeps `terrain_partially_consumed`.
    #[test]
    fn propwash_over_hills_warns_terrain_not_consumed_and_needs_no_height() {
        let hills = r#""terrain":{"extent_m":240.0,"nx":48,"ny":48,
            "hill_amplitude_m":8.0,"hill_wavelength_m":90.0,"seed":7}"#;
        let pw: CaseScene = serde_json::from_str(&format!(
            r#"{{"schema_version":"0.1.0","case_name":"pw-hills",
                "operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},
                "solver":{{"kind":"propwash","wing":{{"span_m":6.0,"root_chord_m":1.0,
                "tip_chord_m":1.0,"n_span":12,"n_chord":2}},
                "propeller":{{"radius_m":0.45,"hub_radius_m":0.08,"num_blades":2,
                "rpm":4500.0,"pitch_deg_at_75pct":22.0,"chord_m":0.06,"freestream_m_s":25.0,
                "rho_kg_m3":1.225,"y_center_m":0.0}}}},{hills}}}"#
        ))
        .unwrap();
        let report = preflight(&pw);
        assert!(
            report.warnings.iter().any(|w| w.code == "terrain_not_consumed"),
            "propwash never reads terrain, so it must warn: {:?}",
            report.warnings
        );
        assert!(
            !report.warnings.iter().any(|w| w.code == "terrain_partially_consumed"),
            "propwash must not be credited with a partial consumption: {:?}",
            report.warnings
        );
        assert!(
            !report.blockers.iter().any(|b| b.code == "terrain_without_flight_height"),
            "no solve reads the height, so hills without one must not block: {:?}",
            report.blockers
        );
        assert!(report.ok, "blockers: {:?}", report.blockers);

        // The same hills under vlm keep the partial-consumption warning: the
        // lattice really does read the slope at the stated height.
        let vlm: CaseScene = serde_json::from_str(&format!(
            r#"{{"schema_version":"0.1.0","case_name":"vlm-hills",
                "operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},
                "flight_height_m":30.0,
                "solver":{{"kind":"vlm","wing":{{"span_m":6.0,"root_chord_m":1.0,
                "tip_chord_m":1.0,"n_span":12,"n_chord":2}}}},{hills}}}"#
        ))
        .unwrap();
        let report = preflight(&vlm);
        assert!(
            report.warnings.iter().any(|w| w.code == "terrain_partially_consumed"),
            "vlm reads the slope, so it keeps the partial warning: {:?}",
            report.warnings
        );
        assert!(
            !report.warnings.iter().any(|w| w.code == "terrain_not_consumed"),
            "vlm must not be called a non-reader: {:?}",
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

    /// Propwash solves one slipstream. A twin-engine assembly used to return
    /// the single-engine answer with nothing saying the second engine was
    /// never modelled; the warning names the engine solved and the ones left
    /// out, and a single-engine assembly stays silent.
    #[test]
    fn propwash_with_two_propeller_engines_warns_which_one_is_solved() {
        let engine = |name: &str, y: f64| {
            format!(
                r#"{{"name":"{name}","kind":"engine","params":{{"kind":"engine","engine_kind":"propeller","housing":{{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,"axial_stations":6,"radial_points":24}},"position":[0.5,{y},0.0],"propeller":{{"num_blades":2,"radius_m":0.45,"rpm":4500.0}}}}}}"#
            )
        };
        let wing = r#"{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}"#;
        let twin = format!(
            r#"{{"schema_version":"0.1.0","case_name":"twin","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{{"kind":"propwash"}},"aircraft":{{"name":"twin","components":[{wing},{},{}]}}}}"#,
            engine("engine_left", -2.5),
            engine("engine_right", 2.5)
        );
        let scene = CaseScene::from_json_str(&twin).unwrap();
        let report = preflight(&scene);
        let warning = report
            .warnings
            .iter()
            .find(|w| w.code == "propwash_extra_propeller_engines")
            .unwrap_or_else(|| panic!("no twin-engine warning: {:?}", report.warnings));
        assert!(
            warning.message.contains("engine_left") && warning.message.contains("engine_right"),
            "the warning must name the solved engine and the unmodelled one: {}",
            warning.message
        );
        assert!(report.ok, "a warning must not block: {:?}", report.blockers);

        // One propeller engine: the same assembly shape stays silent.
        let single = format!(
            r#"{{"schema_version":"0.1.0","case_name":"single","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{{"kind":"propwash"}},"aircraft":{{"name":"single","components":[{wing},{}]}}}}"#,
            engine("engine_left", -2.5)
        );
        let scene = CaseScene::from_json_str(&single).unwrap();
        let report = preflight(&scene);
        assert!(
            !report
                .warnings
                .iter()
                .any(|w| w.code == "propwash_extra_propeller_engines"),
            "a single engine must not warn: {:?}",
            report.warnings
        );
    }

    /// Engine position semantics: the housing centre, finite. A
    /// non-finite component is a named blocker (the viewport, CAD
    /// build and propwash each already refuse or skip it; preflight
    /// used to bless it), and the trainer's finite centres pass.
    #[test]
    fn a_non_finite_engine_position_is_a_named_blocker() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"twin","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"propwash"},"aircraft":{"name":"twin","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}},{"name":"engine_left","kind":"engine","params":{"kind":"engine","engine_kind":"propeller","housing":{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,"axial_stations":6,"radial_points":24},"position":[0.5,-2.5,0.0],"propeller":{"num_blades":2,"radius_m":0.45,"rpm":4500.0}}}]}}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        let report = preflight(&scene);
        assert!(
            report.ok,
            "finite trainer centre must pass: {:?}",
            report.blockers
        );

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut scene = scene.clone();
            for component in &mut scene.aircraft.as_mut().unwrap().components {
                if let ComponentParams::Engine { position, .. } = &mut component.params {
                    position[0] = bad;
                }
            }
            let report = preflight(&scene);
            let blocker = report
                .blockers
                .iter()
                .find(|b| b.code == "bad_engine_position")
                .unwrap_or_else(|| panic!("{bad} must block: {:?}", report.blockers));
            assert!(
                blocker.message.contains("engine_left")
                    && blocker.message.contains("housing centre"),
                "blocker must name the engine and the semantics: {}",
                blocker.message
            );
        }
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

    /// A rigid scene with no bodies, a bad step, or a bad body is refused
    /// loudly, and a complete rigid scene passes preflight (passing
    /// preflight means the inputs are complete; `run_scene` then solves
    /// it with the R3 XPBD evolution).
    #[test]
    fn rigid_scenes_fail_loudly_on_missing_or_bad_inputs() {
        let rigid = |rigid_json: &str| {
            scene_for(
                &format!(r#"{{"kind":"rigid","rigid":{rigid_json}}}"#),
                0.0,
            )
        };
        let ground = r#"{"name":"ground","mass_kg":0.0,"position_m":[0.0,0.0,0.0],"is_static":true,"shape":{"kind":"plane","normal":[0.0,1.0,0.0],"offset_m":0.0}}"#;
        let box_body = r#"{"name":"crate","mass_kg":2.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}"#;

        // No bodies at all.
        let report = preflight(&rigid(r#"{"bodies":[]}"#));
        assert!(!report.ok);
        assert!(
            report.blockers.iter().any(|b| b.code == "rigid_no_bodies"),
            "{:?}",
            report.blockers
        );

        // A body with no mass, a zero time step, and zero steps.
        let report = preflight(&rigid(
            r#"{"dt_s":0.0,"steps":0,"bodies":[{"name":"crate","mass_kg":0.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}]}"#,
        ));
        assert!(!report.ok);
        let codes: Vec<&str> = report.blockers.iter().map(|b| b.code.as_str()).collect();
        assert!(codes.contains(&"rigid_bad_mass"), "{codes:?}");
        assert!(codes.contains(&"rigid_bad_dt"), "{codes:?}");
        assert!(codes.contains(&"rigid_bad_steps"), "{codes:?}");

        // Duplicate names and a degenerate shape.
        let report = preflight(&rigid(&format!(
            r#"{{"bodies":[{ground},{box_body},{{"name":"crate","mass_kg":1.0,"position_m":[0.0,2.0,0.0],"shape":{{"kind":"sphere","radius_m":0.0}}}}]}}"#
        )));
        assert!(!report.ok);
        let codes: Vec<&str> = report.blockers.iter().map(|b| b.code.as_str()).collect();
        assert!(codes.contains(&"rigid_duplicate_body_name"), "{codes:?}");
        assert!(codes.contains(&"rigid_bad_shape"), "{codes:?}");

        // Complete: a static ground plane and a dynamic box pass.
        let report = preflight(&rigid(&format!(
            r#"{{"gravity_m_s2":[0.0,-9.81,0.0],"dt_s":0.0166667,"steps":60,"bodies":[{ground},{box_body}]}}"#
        )));
        assert!(report.ok, "blockers: {:?}", report.blockers);

        // Adversarial cycle 6: finite extremes that validated
        // clean and refused (or NaN'd) at run — mass 1e-308/1e308,
        // radius 1e308/1e-308, velocity/gravity 1e308.
        for (json, code) in [
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1e-308,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
                "rigid_bad_mass",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1e308,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
                "rigid_bad_mass",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":1e308}}]}"#,
                "rigid_bad_shape",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":1e-308}}]}"#,
                "rigid_bad_shape",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"velocity_m_s":[1e308,0.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
                "rigid_bad_position",
            ),
            (
                r#"{"gravity_m_s2":[0.0,-1e308,0.0],"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
                "rigid_bad_gravity",
            ),
            // Adversarial cycle 7: world-coordinate cap. Position
            // 1e308 validated clean and "rested" with invented
            // lateral drift; terrain height 1e308 and mesh vertex
            // 1e308 validated clean and NaN'd / energy-refused at
            // run. At the 1e6 cap itself a scene still passes
            // (checked below the loop).
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[1e308,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
                "rigid_bad_position",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[1000001.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
                "rigid_bad_position",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}],"terrain":{"origin_xz_m":[1e308,0.0],"spacing_xz_m":[1.0,1.0],"rows":2,"cols":2,"heights_m":[0.0,0.0,0.0,0.0]}}"#,
                "rigid_bad_terrain",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}],"terrain":{"origin_xz_m":[-1.0,-1.0],"spacing_xz_m":[1.0,1.0],"rows":2,"cols":2,"heights_m":[1e308,1e308,1e308,1e308]}}"#,
                "rigid_bad_terrain",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}],"terrain":{"origin_xz_m":[-1.0,-1.0],"spacing_xz_m":[1e-308,1.0],"rows":2,"cols":2,"heights_m":[0.0,1.0,0.0,1.0]}}"#,
                "rigid_bad_terrain",
            ),
            (
                r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}],"static_meshes":[{"name":"m","vertices_m":[[1e308,0.0,0.0],[1e308,1.0,0.0],[1e308,0.0,1.0]],"triangles":[[0,1,2]]}]}"#,
                "rigid_bad_mesh",
            ),
        ] {
            let report = preflight(&rigid(json));
            assert!(
                report.blockers.iter().any(|b| b.code == code),
                "{code} expected for {json}: {:?}",
                report.blockers
            );
        }
        // At the cap itself the scene still validates: the bound
        // refuses absurd coordinates, not far-field scenes.
        let report = preflight(&rigid(
            r#"{"bodies":[{"name":"bob","mass_kg":1.0,"position_m":[1000000.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.2}}]}"#,
        ));
        assert!(report.ok, "blockers: {:?}", report.blockers);
    }

    /// Adversarial cycle 4: each of these validated clean and then
    /// failed late, teleported, or dragged a body like a conveyor.
    #[test]
    fn rigid_dynamic_plane_static_velocity_and_budgets_are_blockers() {
        let rigid = |rigid_json: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"rigid-adv","operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":1000.0}},"solver":{{"kind":"rigid","rigid":{rigid_json}}}}}"#
            ))
            .unwrap()
        };
        let ground = r#"{"name":"ground","mass_kg":0.0,"position_m":[0.0,0.0,0.0],"is_static":true,"shape":{"kind":"plane","normal":[0.0,1.0,0.0],"offset_m":0.0}}"#;
        let crate_ = r#"{"name":"crate","mass_kg":2.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}"#;
        let codes = |json: String| {
            preflight(&rigid(&json))
                .blockers
                .iter()
                .map(|b| b.code.clone())
                .collect::<Vec<_>>()
        };
        let dyn_plane = ground
            .replace(r#""is_static":true"#, r#""is_static":false"#)
            .replace(r#""mass_kg":0.0"#, r#""mass_kg":5.0"#);
        assert!(codes(format!(r#"{{"bodies":[{dyn_plane},{crate_}]}}"#))
            .contains(&"rigid_dynamic_plane".to_string()));
        let moving_ground = ground.replace(
            r#""is_static":true"#,
            r#""is_static":true,"velocity_m_s":[100.0,0.0,0.0]"#,
        );
        assert!(codes(format!(r#"{{"bodies":[{moving_ground},{crate_}]}}"#))
            .contains(&"rigid_static_velocity".to_string()));
        let unnamed = crate_.replace(r#""name":"crate""#, r#""name":"""#);
        assert!(codes(format!(r#"{{"bodies":[{ground},{unnamed}]}}"#))
            .contains(&"rigid_empty_body_name".to_string()));
        assert!(codes(format!(
            r#"{{"steps":4294967295,"bodies":[{ground},{crate_}]}}"#
        ))
        .contains(&"rigid_bad_steps".to_string()));
        assert!(codes(format!(
            r#"{{"dt_s":1000000000.0,"steps":2,"bodies":[{ground},{crate_}]}}"#
        ))
        .contains(&"rigid_bad_dt".to_string()));
    }


    /// Step R6: joint nonsense is a preflight blocker, never a
    /// silently ignored field or a late solve failure. A valid
    /// hinge scene passes.
    #[test]
    fn rigid_joint_nonsense_is_a_blocker() {
        let rigid = |rigid_json: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"rigid-joints","operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":1000.0}},"solver":{{"kind":"rigid","rigid":{rigid_json}}}}}"#
            ))
            .unwrap()
        };
        let pivot = r#"{"name":"pivot","mass_kg":0.0,"position_m":[0.0,2.0,0.0],"is_static":true,"shape":{"kind":"box","half_extents_m":[0.05,0.05,0.05]}}"#;
        let bob = r#"{"name":"bob","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.1}}"#;
        let ground = r#"{"name":"ground","mass_kg":0.0,"position_m":[0.0,0.0,0.0],"is_static":true,"shape":{"kind":"plane","normal":[0.0,1.0,0.0],"offset_m":0.0}}"#;
        let codes = |json: String| {
            preflight(&rigid(&json))
                .blockers
                .iter()
                .map(|b| b.code.clone())
                .collect::<Vec<_>>()
        };
        let scene_with = |joint: &str| {
            format!(r#"{{"bodies":[{pivot},{bob}],"joints":[{joint}]}}"#)
        };
        // Valid hinge passes clean.
        let report = preflight(&rigid(&scene_with(
            r#"{"name":"hinge","kind":"hinge","body_a":"pivot","body_b":"bob","anchor_b_m":[0.0,1.0,0.0],"axis_a":[0.0,0.0,1.0],"angle_limits_rad":[-0.5,0.5]}"#,
        )));
        assert!(report.ok, "blockers: {:?}", report.blockers);
        // Missing body, self-joint, duplicate joint name.
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"ghost"}"#
        ))
        .contains(&"rigid_joint_missing_body".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"bob","body_b":"bob"}"#
        ))
        .contains(&"rigid_joint_self".to_string()));
        assert!(codes(format!(
            r#"{{"bodies":[{pivot},{bob}],"joints":[{{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob"}},{{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob"}}]}}"#
        ))
        .contains(&"rigid_duplicate_joint_name".to_string()));
        // Both static, plane anchor.
        let static_bob = bob.replace(
            r#""mass_kg":1.0"#,
            r#""mass_kg":1.0,"is_static":true"#,
        );
        assert!(codes(format!(
            r#"{{"bodies":[{pivot},{static_bob}],"joints":[{{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob"}}]}}"#
        ))
        .contains(&"rigid_joint_both_static".to_string()));
        assert!(codes(format!(
            r#"{{"bodies":[{ground},{bob}],"joints":[{{"name":"j","kind":"ball","body_a":"ground","body_b":"bob"}}]}}"#
        ))
        .contains(&"rigid_joint_plane_body".to_string()));
        // Inapplicable field, missing axis, inverted limits, drive
        // without compliance, bad compliance/break/length.
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob","angle_limits_rad":[-0.5,0.5]}"#
        ))
        .contains(&"rigid_joint_inapplicable_field".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"hinge","body_a":"pivot","body_b":"bob"}"#
        ))
        .contains(&"rigid_joint_missing_axis".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"hinge","body_a":"pivot","body_b":"bob","axis_a":[0.0,0.0,1.0],"angle_limits_rad":[0.5,-0.5]}"#
        ))
        .contains(&"rigid_joint_bad_angle_limits".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"hinge","body_a":"pivot","body_b":"bob","axis_a":[0.0,0.0,1.0],"drive_target_angle_rad":0.5}"#
        ))
        .contains(&"rigid_joint_bad_drive".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob","compliance_m_per_n":-0.001}"#
        ))
        .contains(&"rigid_joint_bad_compliance".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob","break_force_n":0.0}"#
        ))
        .contains(&"rigid_joint_bad_break_threshold".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"distance","body_a":"pivot","body_b":"bob","rest_length_m":-1.0}"#
        ))
        .contains(&"rigid_joint_bad_length".to_string()));
        // Adversarial cycle 6: validate/run disagreements and
        // silently-inert extremes. Drive target outside its limits
        // (rigid crate refused, preflight passed); distance/rope
        // anchors starting coincident with no rest length (captured
        // rest 0, refused at run); anchor/compliance/rest magnitudes
        // whose XPBD arithmetic overflows so the joint silently did
        // nothing reporting force 0.
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"hinge","body_a":"pivot","body_b":"bob","axis_a":[0.0,0.0,1.0],"angle_limits_rad":[-0.3,0.3],"drive_target_angle_rad":1.0,"drive_compliance_rad_per_nm":0.02}"#
        ))
        .contains(&"rigid_joint_bad_drive".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"distance","body_a":"pivot","body_b":"bob","anchor_a_m":[0.0,-1.0,0.0]}"#
        ))
        .contains(&"rigid_joint_bad_length".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"rope","body_a":"pivot","body_b":"bob","anchor_a_m":[0.0,-1.0,0.0]}"#
        ))
        .contains(&"rigid_joint_bad_length".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob","anchor_a_m":[1e308,0.0,0.0]}"#
        ))
        .contains(&"rigid_joint_bad_anchor".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob","compliance_m_per_n":1e308}"#
        ))
        .contains(&"rigid_joint_bad_compliance".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"distance","body_a":"pivot","body_b":"bob","rest_length_m":1e308}"#
        ))
        .contains(&"rigid_joint_bad_length".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"distance","body_a":"pivot","body_b":"bob","length_limits_m":[0.0,1e308]}"#
        ))
        .contains(&"rigid_joint_bad_length".to_string()));
        // Cycle 7 kinds: valid prismatic and six_dof joints pass;
        // their nonsense is refused by name (mirrors the crate).
        let report = preflight(&rigid(&scene_with(
            r#"{"name":"slide","kind":"prismatic","body_a":"pivot","body_b":"bob","anchor_b_m":[0.0,1.0,0.0],"axis_a":[1.0,0.0,0.0],"slide_limits_m":[-0.5,0.5],"friction_force_n":4.0}"#,
        )));
        assert!(report.ok, "blockers: {:?}", report.blockers);
        let report = preflight(&rigid(&scene_with(
            r#"{"name":"gimbal","kind":"six_dof","body_a":"pivot","body_b":"bob","anchor_b_m":[0.0,1.0,0.0],"linear_limits_m":[[-0.2,0.2],null,null],"angular_limits_rad":[null,null,[-0.3,0.3]],"friction_torque_nm":1.0}"#,
        )));
        assert!(report.ok, "blockers: {:?}", report.blockers);
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"prismatic","body_a":"pivot","body_b":"bob"}"#
        ))
        .contains(&"rigid_joint_missing_axis".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"prismatic","body_a":"pivot","body_b":"bob","axis_a":[1.0,0.0,0.0],"slide_limits_m":[0.5,-0.5]}"#
        ))
        .contains(&"rigid_joint_bad_slide_limits".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"prismatic","body_a":"pivot","body_b":"bob","axis_a":[1.0,0.0,0.0],"slide_drive_target_m":0.1}"#
        ))
        .contains(&"rigid_joint_bad_drive".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"six_dof","body_a":"pivot","body_b":"bob","linear_limits_m":[[0.2,-0.2],null,null]}"#
        ))
        .contains(&"rigid_joint_bad_linear_limits".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"six_dof","body_a":"pivot","body_b":"bob","angular_limits_rad":[null,null,[-4.0,4.0]]}"#
        ))
        .contains(&"rigid_joint_bad_angular_limits".to_string()));
        // Drive on a locked axis, friction with no free axis,
        // inapplicable friction, plasticity without compliance.
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"six_dof","body_a":"pivot","body_b":"bob","linear_drive_target_m":[0.1,0.0,0.0],"linear_drive_compliance_m_per_n":0.01}"#
        ))
        .contains(&"rigid_joint_bad_drive".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"six_dof","body_a":"pivot","body_b":"bob","friction_force_n":4.0}"#
        ))
        .contains(&"rigid_joint_bad_friction".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"fixed","body_a":"pivot","body_b":"bob","friction_torque_nm":1.0}"#
        ))
        .contains(&"rigid_joint_inapplicable_field".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"distance","body_a":"pivot","body_b":"bob","plastic_yield_force_n":100.0}"#
        ))
        .contains(&"rigid_joint_bad_plasticity".to_string()));
        assert!(codes(scene_with(
            r#"{"name":"j","kind":"ball","body_a":"pivot","body_b":"bob","slide_limits_m":[-0.5,0.5]}"#
        ))
        .contains(&"rigid_joint_inapplicable_field".to_string()));
        // dt below the arithmetic floor and the work budget.
        assert!(codes(format!(
            r#"{{"dt_s":1e-200,"steps":60,"bodies":[{pivot},{bob}]}}"#
        ))
        .contains(&"rigid_bad_dt".to_string()));
        let many_joints = (0..60)
            .map(|i| {
                format!(
                    r#"{{"name":"j{i}","kind":"ball","body_a":"pivot","body_b":"bob"}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        assert!(codes(format!(
            r#"{{"dt_s":0.016667,"steps":1000000,"bodies":[{pivot},{bob}],"joints":[{many_joints}]}}"#
        ))
        .contains(&"rigid_work_budget".to_string()));
    }

    /// Adversarial cycle 4: duplicate component, negative span and a
    /// panel count that aborted the process all validated clean.
    #[test]
    fn bad_aircraft_assembly_and_wing_numbers_are_blockers() {
        let scene = |components: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv-aircraft","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{{"kind":"vlm"}},"aircraft":{{"name":"trainer","components":[{components}]}}}}"#
            ))
            .unwrap()
        };
        let wing = |span: f64, stations: usize| {
            format!(
                r#"{{"name":"main_wing","kind":"wing","params":{{"kind":"wing","span_m":{span},"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":{stations},"chord_points":24}}}}"#
            )
        };
        let codes = |s: &CaseScene| {
            preflight(s)
                .blockers
                .iter()
                .map(|b| b.code.clone())
                .collect::<Vec<_>>()
        };
        assert!(preflight(&scene(&wing(10.0, 9))).ok);
        assert!(codes(&scene(&wing(-10.0, 9))).contains(&"bad_aircraft_wing".to_string()));
        assert!(codes(&scene(&wing(10.0, 100000))).contains(&"bad_aircraft_wing".to_string()));
        let dup = format!("{},{}", wing(10.0, 9), wing(10.0, 9));
        assert!(codes(&scene(&dup)).contains(&"bad_aircraft_assembly".to_string()));
    }

    /// Adversarial cycle 4 iteration 2: propwash over a swept
    /// aircraft wing, with jet engines, with no engine, and with a
    /// negative-rpm propeller all validated clean and failed in run;
    /// negative fuselage / inverted nacelle radii were ignored.
    #[test]
    fn propwash_aircraft_contract_and_component_numbers_are_blockers() {
        let wing = r#"{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24,"sweep_deg":15.0}}"#;
        let flat_wing = wing.replace(r#","sweep_deg":15.0"#, "");
        let prop_engine = r#"{"name":"engine_left","kind":"engine","params":{"kind":"engine","engine_kind":"propeller","housing":{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,"axial_stations":6,"radial_points":24},"position":[0.5,-2.5,0.0],"propeller":{"radius_m":0.45,"num_blades":2,"rpm":4500.0}}}"#;
        let jet_engine = prop_engine
            .replace(r#""engine_kind":"propeller""#, r#""engine_kind":"jet""#)
            .replace(
                r#","propeller":{"radius_m":0.45,"num_blades":2,"rpm":4500.0}"#,
                r#","jet":{"thrust_n":5000.0,"exhaust_velocity_m_s":300.0}"#,
            );
        let bad_rpm = prop_engine.replace(r#""rpm":4500.0"#, r#""rpm":-4500.0"#);
        let scene = |solver: &str, components: String| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv2","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{{"kind":"{solver}"}},"aircraft":{{"name":"trainer","components":[{components}]}}}}"#
            ))
            .unwrap()
        };
        let codes = |s: &CaseScene| {
            preflight(s)
                .blockers
                .iter()
                .map(|b| b.code.clone())
                .collect::<Vec<_>>()
        };
        assert!(preflight(&scene("propwash", format!("{flat_wing},{prop_engine}"))).ok);
        assert!(codes(&scene("propwash", format!("{wing},{prop_engine}")))
            .contains(&"propwash_wing_planform".to_string()));
        assert!(codes(&scene("propwash", format!("{flat_wing},{jet_engine}")))
            .contains(&"propwash_no_propeller_engine".to_string()));
        assert!(codes(&scene("propwash", flat_wing.to_string()))
            .contains(&"propwash_no_propeller_engine".to_string()));
        assert!(codes(&scene("propwash", format!("{flat_wing},{bad_rpm}")))
            .contains(&"bad_aircraft_component".to_string()));
        let neg_fuselage = r#"{"name":"fuselage","kind":"fuselage","params":{"kind":"fuselage","length_m":-6.0,"max_radius_m":0.8,"axial_stations":13,"radial_points":24}}"#;
        assert!(codes(&scene("vlm", format!("{flat_wing},{neg_fuselage}")))
            .contains(&"bad_aircraft_component".to_string()));
        let inverted_nacelle = r#"{"name":"nacelle_left","kind":"nacelle","params":{"kind":"nacelle","length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":2.0,"axial_stations":6,"radial_points":24}}"#;
        assert!(codes(&scene("vlm", format!("{flat_wing},{inverted_nacelle}")))
            .contains(&"bad_aircraft_component".to_string()));
        // Second wing: warning, not silence.
        let second_wing = flat_wing.replace("main_wing", "tail_wing");
        let report = preflight(&scene("vlm", format!("{flat_wing},{second_wing}")));
        assert!(report.ok, "{:?}", report.blockers);
        assert!(report
            .warnings
            .iter()
            .any(|w| w.code == "aircraft_extra_wings_not_modelled"
                && w.message.contains("tail_wing")));
    }

    /// Adversarial cycle 5, remaining-broken 1+4: a 0.001 kg body
    /// under a 10000 kg body ejected metres with no warning, and a
    /// plane body at y=100 with offset 0 silently put the surface at
    /// y=100. Both are warnings now, naming the ratio / the surface;
    /// ordinary scenes stay silent.
    #[test]
    fn rigid_mass_ratio_and_plane_position_warn_by_name() {
        let scene = |bodies: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv5-rigid","operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":1000.0}},"solver":{{"kind":"rigid","rigid":{{"steps":120,"bodies":[{bodies}]}}}}}}"#
            ))
            .unwrap()
        };
        let ground = r#"{"name":"ground","mass_kg":0.0,"position_m":[0.0,0.0,0.0],"is_static":true,"shape":{"kind":"plane","normal":[0.0,1.0,0.0],"offset_m":0.0}}"#;
        let light = r#"{"name":"light","mass_kg":0.001,"position_m":[0.0,0.5,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}"#;
        let heavy = r#"{"name":"heavy","mass_kg":10000.0,"position_m":[0.0,1.51,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}"#;
        let report = preflight(&scene(&format!("{ground},{light},{heavy}")));
        assert!(report.ok, "warning, not blocker: {:?}", report.blockers);
        let w = report
            .warnings
            .iter()
            .find(|w| w.code == "rigid_extreme_mass_ratio")
            .unwrap_or_else(|| panic!("no mass-ratio warning: {:?}", report.warnings));
        assert!(w.message.contains("1.000e7:1"), "{}", w.message);
        assert!(w.message.contains("'light'") && w.message.contains("'heavy'"), "{}", w.message);
        // Exactly 50:1 warns (inclusive threshold, cycle 7: a
        // measured pitched-heavy-box collapse case).
        let fifty = heavy.replace("10000.0", "0.05");
        let report = preflight(&scene(&format!("{ground},{light},{fifty}")));
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.code == "rigid_extreme_mass_ratio"),
            "{:?}",
            report.warnings
        );
        // 10:1 holds in the measured stack sweep: silent.
        let ten = heavy.replace("10000.0", "0.01");
        let report = preflight(&scene(&format!("{ground},{light},{ten}")));
        assert!(
            !report.warnings.iter().any(|w| w.code == "rigid_extreme_mass_ratio"),
            "{:?}",
            report.warnings
        );
        // Plane position shifts the surface; offset alone does not warn.
        let raised = ground.replace("[0.0,0.0,0.0]", "[0.0,100.0,0.0]");
        let crate_ = r#"{"name":"crate","mass_kg":2.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}"#;
        let report = preflight(&scene(&format!("{raised},{crate_}")));
        let w = report
            .warnings
            .iter()
            .find(|w| w.code == "rigid_plane_position_offset")
            .unwrap_or_else(|| panic!("no plane warning: {:?}", report.warnings));
        assert!(w.message.contains("[0.0, 100.0, 0.0]"), "{}", w.message);
        let offset_only = ground.replace(r#""offset_m":0.0"#, r#""offset_m":100.0"#);
        let report = preflight(&scene(&format!("{offset_only},{crate_}")));
        assert!(
            !report.warnings.iter().any(|w| w.code == "rigid_plane_position_offset"),
            "{:?}",
            report.warnings
        );
    }

    /// Adversarial cycle 5, remaining-broken 2+3: non-wing components
    /// and material assignments were silently unmodelled/unconsumed
    /// by aero solves; an assembly under a non-aircraft solver was
    /// ignored whole. All named now.
    #[test]
    fn aircraft_unmodelled_and_materials_unconsumed_warn_by_name() {
        let wing = r#"{"name":"main_wing","kind":"wing","material":"Al 7075-T6","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}"#;
        let fuselage = r#"{"name":"fuselage","kind":"fuselage","params":{"kind":"fuselage","length_m":6.0,"max_radius_m":0.8,"axial_stations":13,"radial_points":24}}"#;
        let engine = r#"{"name":"engine_left","kind":"engine","params":{"kind":"engine","engine_kind":"propeller","housing":{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,"axial_stations":6,"radial_points":24},"position":[0.5,1000.0,0.0],"propeller":{"radius_m":0.45,"num_blades":2,"rpm":4500.0}}}"#;
        let scene = |solver: &str, extra: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv5-aircraft","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{{"kind":"{solver}"}},"aircraft":{{"name":"trainer","components":[{wing},{fuselage},{engine}]}}{extra}}}"#
            ))
            .unwrap()
        };
        let report = preflight(&scene("vlm", ""));
        assert!(report.ok, "{:?}", report.blockers);
        let w = report
            .warnings
            .iter()
            .find(|w| w.code == "aircraft_components_not_modelled")
            .unwrap_or_else(|| panic!("no unmodelled warning: {:?}", report.warnings));
        assert!(w.message.contains("'fuselage' (fuselage)"), "{}", w.message);
        assert!(w.message.contains("'engine_left' (engine)"), "{}", w.message);
        let w = report
            .warnings
            .iter()
            .find(|w| w.code == "materials_not_consumed")
            .unwrap_or_else(|| panic!("no materials warning: {:?}", report.warnings));
        assert!(w.message.contains("Al 7075-T6"), "{}", w.message);
        // Propwash models the propeller engine: fuselage still named,
        // engine not named as unmodelled.
        let report = preflight(&scene("propwash", ""));
        let w = report
            .warnings
            .iter()
            .find(|w| w.code == "aircraft_components_not_modelled")
            .unwrap_or_else(|| panic!("no unmodelled warning: {:?}", report.warnings));
        assert!(w.message.contains("'fuselage'"), "{}", w.message);
        assert!(!w.message.contains("'engine_left' (engine)"), "{}", w.message);
        // Panel ignores the assembly whole; an unknown material in an
        // assignment is named as unconsumed, not silently accepted.
        let extra = r#","airfoil":{"kind":"naca4","code":"0012"},"named_selections":[{"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}}],"material_assignments":[{"selection":"wing_sel","material":"Unobtainium-9000"}]"#;
        let report = preflight(&scene("panel2d", extra));
        assert!(report.ok, "{:?}", report.blockers);
        assert!(report.warnings.iter().any(|w| w.code == "aircraft_not_consumed"));
        let w = report
            .warnings
            .iter()
            .find(|w| w.code == "materials_not_consumed")
            .unwrap_or_else(|| panic!("no materials warning: {:?}", report.warnings));
        assert!(w.message.contains("Unobtainium-9000"), "{}", w.message);
    }

    /// Adversarial cycle 5 loop: rans/lbm/unsteady/terrain grids at
    /// absurd sizes validated clean and aborted allocating (terrain
    /// inside preflight itself). Named budgets now refuse them.
    #[test]
    fn solver_grid_budgets_are_blockers() {
        let scene = |solver: &str, extra: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv5-budget","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{solver}{extra}}}"#
            ))
            .unwrap()
        };
        let codes = |s: &CaseScene| {
            preflight(s).blockers.iter().map(|b| b.code.clone()).collect::<Vec<_>>()
        };
        assert!(codes(&scene(
            r#"{"kind":"rans","rans":{"reynolds":3000000.0,"freestream_u":1.0,"iterations":1000000000,"nx":100000,"ny":100000,"nz":100000}}"#,
            ""
        ))
        .contains(&"rans_grid_budget".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"rans","rans":{"reynolds":3000000.0,"freestream_u":1.0,"iterations":60,"nx":0,"ny":12,"nz":6}}"#,
            ""
        ))
        .contains(&"rans_grid_budget".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"lbm_poiseuille_cpu","lbm":{"nx":100000,"ny":100000,"nz":100000,"steps":4000000000,"omega":1.0,"body_fx":0.00001}}"#,
            ""
        ))
        .contains(&"lbm_grid_budget".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":5.0,"amp_alpha_deg":5.0,"reduced_freq_k":0.1,"static_stall_deg":15.0,"steps_per_cycle":1000000000,"cycles":1000000000,"enable_gust":false}}"#,
            ""
        ))
        .contains(&"unsteady_step_budget".to_string()));
        // Terrain: refused by name, not by an 80 GB allocation abort.
        let report = preflight(&scene(
            r#"{"kind":"vlm"}"#,
            r#","terrain":{"extent_m":240,"nx":100000,"ny":100000,"hill_amplitude_m":2.0,"hill_wavelength_m":300},"flight_height_m":20"#,
        ));
        assert!(
            report.blockers.iter().any(|b| b.code == "bad_terrain"
                && b.message.contains("sample budget")),
            "{:?}",
            report.blockers
        );
        // Shipped-case scales stay admissible.
        assert!(preflight(&scene(
            r#"{"kind":"rans","rans":{"reynolds":3000000.0,"freestream_u":1.0,"iterations":60,"nx":24,"ny":12,"nz":6}}"#,
            ""
        ))
        .ok);
        assert!(preflight(&scene(
            r#"{"kind":"lbm_poiseuille_cpu","lbm":{"nx":8,"ny":21,"nz":4,"steps":1500,"omega":1.0,"body_fx":0.00001}}"#,
            ""
        ))
        .ok);
    }

    /// Adversarial cycle 5 loop: validate/run disagreement (unsteady
    /// chord 0, RANS freestream 0, VLM ground height 0 all validated
    /// clean and failed in the run), a 1e308 m span returning null
    /// coefficients, Re=1e-300 returning cd=4.9e150 unlabelled, and
    /// an inline wing silently overridden by an assembly.
    #[test]
    fn solver_input_mirrors_and_dimension_caps_are_blockers() {
        let scene = |solver: &str, extra: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv5-mirror","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{solver}{extra}}}"#
            ))
            .unwrap()
        };
        let codes = |s: &CaseScene| {
            preflight(s).blockers.iter().map(|b| b.code.clone()).collect::<Vec<_>>()
        };
        assert!(codes(&scene(
            r#"{"kind":"unsteady","unsteady":{"chord_m":0.0,"freestream_m_s":30.0,"mean_alpha_deg":5.0,"amp_alpha_deg":5.0,"reduced_freq_k":0.1,"static_stall_deg":15.0,"steps_per_cycle":180,"cycles":2,"enable_gust":false}}"#,
            ""
        ))
        .contains(&"bad_unsteady_input".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"rans","rans":{"reynolds":3000000.0,"freestream_u":0.0,"iterations":10,"nx":24,"ny":12,"nz":6}}"#,
            ""
        ))
        .contains(&"bad_rans_input".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"rans","rans":{"reynolds":-5.0,"freestream_u":1.0,"iterations":10,"nx":24,"ny":12,"nz":6}}"#,
            ""
        ))
        .contains(&"bad_rans_input".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"lbm_poiseuille_cpu","lbm":{"nx":8,"ny":21,"nz":4,"steps":10,"omega":5.0,"body_fx":0.00001}}"#,
            ""
        ))
        .contains(&"bad_lbm_input".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"vlm","wing":{"span_m":1e308,"root_chord_m":1.5,"tip_chord_m":1.0,"n_span":9,"n_chord":4}}"#,
            ""
        ))
        .contains(&"bad_wing_geometry".to_string()));
        assert!(codes(&scene(
            r#"{"kind":"vlm","wing":{"span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"n_span":9,"n_chord":4,"ground_height_m":0.0}}"#,
            ""
        ))
        .contains(&"bad_wing_geometry".to_string()));
        // Reynolds band warning (panel), silent in band.
        let tiny_re = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"adv5-re","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1e-300},"solver":{"kind":"panel2d"}}"#,
        )
        .unwrap();
        let report = preflight(&tiny_re);
        assert!(report.ok, "{:?}", report.blockers);
        assert!(report
            .warnings
            .iter()
            .any(|w| w.code == "reynolds_outside_verified_band"));
        // Inline wing beside an assembly: named as not consumed.
        let both = scene(
            r#"{"kind":"vlm","wing":{"span_m":999.0,"root_chord_m":1.5,"tip_chord_m":1.0,"n_span":9,"n_chord":4}}"#,
            r#","aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]}"#,
        );
        let report = preflight(&both);
        assert!(
            report.warnings.iter().any(|w| w.code == "inline_wing_not_consumed"),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn rigid_collider_nonsense_is_a_blocker() {
        let rigid = |rigid_json: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"rigid-r8","operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":1000.0}},"solver":{{"kind":"rigid","rigid":{rigid_json}}}}}"#
            ))
            .unwrap()
        };
        let codes = |rigid_json: String| {
            preflight(&rigid(&rigid_json))
                .blockers
                .iter()
                .map(|b| b.code.clone())
                .collect::<Vec<_>>()
        };
        let ball = r#"{"name":"ball","mass_kg":1.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"sphere","radius_m":0.5}}"#;
        // Valid terrain + mesh + CCD passes clean.
        let report = preflight(&rigid(&format!(
            r#"{{"bodies":[{ball}],"ccd_enabled":true,"terrain":{{"origin_xz_m":[-5.0,-5.0],"spacing_xz_m":[1.0,1.0],"rows":2,"cols":2,"heights_m":[0.0,0.0,0.0,0.0]}},"static_meshes":[{{"name":"ground","vertices_m":[[-5.0,0.0,-5.0],[5.0,0.0,-5.0],[5.0,0.0,5.0]],"triangles":[[0,2,1]]}}]}}"#
        )));
        assert!(report.ok, "blockers: {:?}", report.blockers);
        // Bad terrain: wrong heights length, degenerate grid, bad spacing.
        for terrain in [
            r#"{"origin_xz_m":[0.0,0.0],"spacing_xz_m":[1.0,1.0],"rows":2,"cols":2,"heights_m":[0.0,0.0,0.0]}"#,
            r#"{"origin_xz_m":[0.0,0.0],"spacing_xz_m":[1.0,1.0],"rows":1,"cols":4,"heights_m":[0.0,0.0,0.0,0.0]}"#,
            r#"{"origin_xz_m":[0.0,0.0],"spacing_xz_m":[0.0,1.0],"rows":2,"cols":2,"heights_m":[0.0,0.0,0.0,0.0]}"#,
        ] {
            assert!(
                codes(format!(r#"{{"bodies":[{ball}],"terrain":{terrain}}}"#))
                    .contains(&"rigid_bad_terrain".to_string()),
                "{terrain}"
            );
        }
        // Bad mesh: degenerate triangle, out-of-range index, name
        // colliding with a body.
        for mesh in [
            r#"{"name":"m","vertices_m":[[0.0,0.0,0.0],[1.0,0.0,0.0],[2.0,0.0,0.0]],"triangles":[[0,1,2]]}"#,
            r#"{"name":"m","vertices_m":[[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,0.0,1.0]],"triangles":[[0,1,3]]}"#,
            r#"{"name":"ball","vertices_m":[[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,0.0,1.0]],"triangles":[[0,1,2]]}"#,
        ] {
            assert!(
                codes(format!(r#"{{"bodies":[{ball}],"static_meshes":[{mesh}]}}"#))
                    .contains(&"rigid_bad_mesh".to_string()),
                "{mesh}"
            );
        }
    }

    #[test]
    fn rigid_collider_spawn_deep_overlap_warns_in_preflight() {
        // Refresh cycle 8: same threshold/wording as the rigid
        // run report. Sphere r=0.2 at the centre of a closed
        // 2 m cube mesh 'vault': penetration 1.2 m > 0.2 m
        // threshold, warning (not blocker) naming body,
        // collider, depth and remedy. Resting on the cube top
        // (y=1.2) and shallow-sunk (y=1.1, penetration 0.1) do
        // not warn. Sphere centre below flat terrain (y=-0.1:
        // penetration 0.3) warns naming 'terrain'; resting
        // (y=0.2) does not.
        let rigid = |rigid_json: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"rigid-spawn","operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":1000.0}},"solver":{{"kind":"rigid","rigid":{rigid_json}}}}}"#
            ))
            .unwrap()
        };
        let vault = r#"{"name":"vault","vertices_m":[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],"triangles":[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]]}"#;
        let ball_at = |y: f64| {
            format!(
                r#"{{"name":"ball","mass_kg":1.0,"position_m":[0.0,{y},0.0],"shape":{{"kind":"sphere","radius_m":0.2}}}}"#
            )
        };
        let report = preflight(&rigid(&format!(
            r#"{{"bodies":[{}],"static_meshes":[{vault}]}}"#,
            ball_at(0.0)
        )));
        assert!(report.ok, "warning, not blocker: {:?}", report.blockers);
        let warning = report
            .warnings
            .iter()
            .find(|w| w.code == "rigid_collider_spawn_deep_overlap")
            .unwrap_or_else(|| panic!("no spawn warning: {:?}", report.warnings));
        assert!(
            warning.message.contains("'ball'")
                && warning.message.contains("'vault'")
                && warning.message.contains("1.200")
                && warning.message.contains("Move 'ball' outside 'vault'"),
            "{}",
            warning.message
        );
        for y in [1.2, 1.1] {
            let report = preflight(&rigid(&format!(
                r#"{{"bodies":[{}],"static_meshes":[{vault}]}}"#,
                ball_at(y)
            )));
            assert!(
                !report
                    .warnings
                    .iter()
                    .any(|w| w.code == "rigid_collider_spawn_deep_overlap"),
                "y={y} must not warn: {:?}",
                report.warnings
            );
        }
        let terrain = r#"{"origin_xz_m":[-5.0,-5.0],"spacing_xz_m":[10.0,10.0],"rows":2,"cols":2,"heights_m":[0,0,0,0]}"#;
        let report = preflight(&rigid(&format!(
            r#"{{"bodies":[{}],"terrain":{terrain}}}"#,
            ball_at(-0.1)
        )));
        assert!(
            report.warnings.iter().any(|w| {
                w.code == "rigid_collider_spawn_deep_overlap"
                    && w.message.contains("'terrain'")
                    && w.message.contains("0.300")
            }),
            "{:?}",
            report.warnings
        );
        let report = preflight(&rigid(&format!(
            r#"{{"bodies":[{}],"terrain":{terrain}}}"#,
            ball_at(0.2)
        )));
        assert!(
            !report
                .warnings
                .iter()
                .any(|w| w.code == "rigid_collider_spawn_deep_overlap"),
            "resting on terrain must not warn: {:?}",
            report.warnings
        );
    }
}
