//! Pre-flight checker for a parsed scene.

use serde::{Deserialize, Serialize};

use crate::aircraft::ComponentKind;
use crate::named_selection::{selection_target_problem, SelectionTarget};
use crate::scene::{AirfoilSource, CaseScene, SolverChoice};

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
