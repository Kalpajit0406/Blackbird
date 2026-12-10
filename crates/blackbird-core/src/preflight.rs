//! Pre-flight checker for a parsed scene.

use serde::{Deserialize, Serialize};

use crate::aircraft::ComponentKind;
use crate::scene::{AirfoilSource, CaseScene, SolverChoice};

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
    use super::preflight;
    use crate::scene::CaseScene;

    fn scene(airfoil_json: &str, alpha: f64, reynolds: f64, mach: f64, n_crit: f64) -> CaseScene {
        let json = format!(
            r#"{{"schema_version": "0.1.0", "case_name": "preflight-test", "airfoil": {airfoil_json}, "operating_point": {{"angle_of_attack_deg": {alpha}, "reynolds_number": {reynolds}, "mach": {mach}, "n_crit": {n_crit}}}, "atmosphere": {{"geometric_altitude_m": 0.0, "pressure_altitude_m": 0.0, "temperature_offset_k": 0.0}}, "solver": {{"kind": "panel2d"}}}}"#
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
}
