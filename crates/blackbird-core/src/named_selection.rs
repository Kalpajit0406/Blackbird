//! Named selections (F12): name-based references to geometry for a
//! boundary condition, a material assignment, or results scoping.
//!
//! A selection names geometry only — a Gmsh physical group declared in
//! `scene.mesh.physical_groups` or a component of `scene.aircraft` —
//! and is validated against the scene at preflight, never resolved to
//! mesh indices here. The name-reference contract a future step (S1)
//! will use for RANS boundary conditions is: a boundary condition
//! names a selection by its `name` string, and preflight guarantees
//! that name exists and selects the geometry the BC needs. No
//! scene-level BC type exists in this slice; do not invent one.

use serde::{Deserialize, Serialize};

use crate::scene::CaseScene;

/// What geometry a named selection selects. Name-based references only:
/// the target is validated against the scene (mesh spec / assembly) at
/// preflight, never resolved to mesh indices here.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SelectionTarget {
    /// A Gmsh physical group declared in `scene.mesh.physical_groups`.
    PhysicalGroup { group: String },
    /// A component of `scene.aircraft` (F10 assembly), by its name.
    AircraftComponent { component: String },
}

/// A named set of geometry. Names are unique within a scene.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NamedSelection {
    pub name: String,
    pub target: SelectionTarget,
}

/// Binds a named selection to a materials-DB name. The material is
/// resolved where it is consumed (CLI `aircraft build` / mesh
/// generate), never at parse time — preflight is pure and has no
/// filesystem access.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MaterialAssignment {
    /// Name of a `NamedSelection` in the same scene.
    pub selection: String,
    /// Name in the materials library (see `blackbird materials list`).
    pub material: String,
}

/// Returns `None` when the selection resolves against the scene, else
/// `(code, message)` for the first problem found.
pub fn selection_target_problem(
    scene: &CaseScene,
    sel: &NamedSelection,
) -> Option<(String, String)> {
    if sel.name.is_empty() {
        return Some((
            "selection_empty_name".to_string(),
            "named selection name must not be empty: give the selection a non-empty name"
                .to_string(),
        ));
    }

    match &sel.target {
        SelectionTarget::PhysicalGroup { group } => {
            let declared = scene.mesh.as_ref().is_some_and(|mesh| {
                mesh.physical_groups
                    .iter()
                    .any(|physical_group| &physical_group.name == group)
            });
            if declared {
                None
            } else {
                Some((
                    "selection_unknown_group".to_string(),
                    format!(
                        "named selection '{}' targets physical group '{}', which is not declared in the scene's mesh.physical_groups: declare the group in mesh.physical_groups, or retarget the selection",
                        sel.name, group
                    ),
                ))
            }
        }
        SelectionTarget::AircraftComponent { component } => {
            let declared = scene.aircraft.as_ref().is_some_and(|aircraft| {
                aircraft
                    .components
                    .iter()
                    .any(|aircraft_component| &aircraft_component.name == component)
            });
            if declared {
                None
            } else {
                Some((
                    "selection_unknown_component".to_string(),
                    format!(
                        "named selection '{}' targets aircraft component '{}', which is not in the scene's aircraft assembly: add the component to aircraft.components, or retarget the selection",
                        sel.name, component
                    ),
                ))
            }
        }
    }
}

/// Returns the JSON object printed by the CLI `blackbird selection
/// list` command and the MCP `selection.list` tool.
pub fn selection_list_json(scene: &CaseScene) -> serde_json::Value {
    let mut selections = Vec::new();
    for sel in &scene.named_selections {
        let problem = selection_target_problem(scene, sel);
        let resolved = problem.is_none();
        let reason = problem.map(|(_, message)| message);
        let material = scene
            .material_assignments
            .iter()
            .find(|assignment| assignment.selection == sel.name)
            .map(|assignment| assignment.material.clone());
        // `SelectionTarget` is a string-only tagged enum, so this cannot fail;
        // `unwrap_or_default()` would have printed a `null` target, which reads
        // as "unresolved geometry" rather than as the bug it would be.
        let target = serde_json::to_value(&sel.target).unwrap_or_else(|e| {
            serde_json::json!({
                "kind": "serialization_error",
                "error": e.to_string(),
            })
        });
        selections.push(serde_json::json!({
            "name": sel.name,
            "target": target,
            "resolved": resolved,
            "reason": reason,
            "material": material
        }));
    }
    let material_assignments =
        serde_json::to_value(&scene.material_assignments).unwrap_or_else(|_| serde_json::json!([]));
    serde_json::json!({
        "selections": selections,
        "material_assignments": material_assignments
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_scene(
        aircraft: Option<serde_json::Value>,
        mesh: Option<serde_json::Value>,
        named_selections: serde_json::Value,
        material_assignments: serde_json::Value,
    ) -> CaseScene {
        let mut root = serde_json::json!({
            "schema_version": "0.1.0",
            "case_name": "test_case",
            "operating_point": {"angle_of_attack_deg": 5.0, "reynolds_number": 1000000.0},
            "solver": {"kind": "vlm"},
            "named_selections": named_selections,
            "material_assignments": material_assignments,
        });
        if let Some(aircraft) = aircraft {
            root["aircraft"] = aircraft;
        }
        if let Some(mesh) = mesh {
            root["mesh"] = mesh;
        }
        CaseScene::from_json_str(&root.to_string()).expect("test scene must parse")
    }

    #[test]
    fn selection_target_serializes_tagged_snake_case() {
        let group_selection = NamedSelection {
            name: "solid_selection".to_owned(),
            target: SelectionTarget::PhysicalGroup {
                group: "solid".to_owned(),
            },
        };
        let group_json = serde_json::to_string(&group_selection).unwrap();
        assert!(group_json.contains("\"kind\":\"physical_group\""));
        assert!(group_json.contains("\"group\":\"solid\""));
        let group_round_trip: NamedSelection = serde_json::from_str(&group_json).unwrap();
        assert_eq!(group_round_trip, group_selection);

        let component_selection = NamedSelection {
            name: "wing_selection".to_owned(),
            target: SelectionTarget::AircraftComponent {
                component: "main_wing".to_owned(),
            },
        };
        let component_json = serde_json::to_string(&component_selection).unwrap();
        assert!(component_json.contains("\"kind\":\"aircraft_component\""));
        assert!(component_json.contains("\"component\":\"main_wing\""));
        let component_round_trip: NamedSelection = serde_json::from_str(&component_json).unwrap();
        assert_eq!(component_round_trip, component_selection);
    }

    #[test]
    fn selection_target_problem_reports_unknown_group_and_component() {
        let scene = build_scene(
            None,
            None,
            serde_json::json!([
                {
                    "name": "solid_selection",
                    "target": {"kind": "physical_group", "group": "solid"}
                },
                {
                    "name": "wing_selection",
                    "target": {"kind": "aircraft_component", "component": "main_wing"}
                }
            ]),
            serde_json::json!([]),
        );

        let group_problem = selection_target_problem(&scene, &scene.named_selections[0]).unwrap();
        assert_eq!(group_problem.0, "selection_unknown_group");
        assert!(group_problem.1.contains("solid"));
        assert!(group_problem.1.contains("retarget"));

        let component_problem =
            selection_target_problem(&scene, &scene.named_selections[1]).unwrap();
        assert_eq!(component_problem.0, "selection_unknown_component");
        assert!(component_problem.1.contains("main_wing"));
        assert!(component_problem.1.contains("retarget"));
    }

    #[test]
    fn selection_target_problem_resolves_declared_targets() {
        let aircraft: serde_json::Value = serde_json::from_str(
            r#"{"name":"t","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]}"#,
        )
        .unwrap();
        let mesh: serde_json::Value = serde_json::from_str(
            r#"{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]}"#,
        )
        .unwrap();
        let scene = build_scene(
            Some(aircraft),
            Some(mesh),
            serde_json::json!([
                {
                    "name": "solid_selection",
                    "target": {"kind": "physical_group", "group": "solid"}
                },
                {
                    "name": "wing_selection",
                    "target": {"kind": "aircraft_component", "component": "main_wing"}
                }
            ]),
            serde_json::json!([]),
        );

        assert!(selection_target_problem(&scene, &scene.named_selections[0]).is_none());
        assert!(selection_target_problem(&scene, &scene.named_selections[1]).is_none());
    }

    #[test]
    fn selection_target_problem_reports_empty_name() {
        let scene = build_scene(
            None,
            None,
            serde_json::json!([
                {
                    "name": "",
                    "target": {"kind": "physical_group", "group": "solid"}
                }
            ]),
            serde_json::json!([]),
        );

        let problem = selection_target_problem(&scene, &scene.named_selections[0]).unwrap();
        assert_eq!(problem.0, "selection_empty_name");
    }

    #[test]
    fn selection_list_json_marks_dangling_selection_unresolved() {
        let mesh: serde_json::Value = serde_json::from_str(
            r#"{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]}"#,
        )
        .unwrap();
        let scene = build_scene(
            None,
            Some(mesh),
            serde_json::json!([
                {
                    "name": "solid_selection",
                    "target": {"kind": "physical_group", "group": "solid"}
                },
                {
                    "name": "wing_selection",
                    "target": {"kind": "aircraft_component", "component": "main_wing"}
                }
            ]),
            serde_json::json!([
                {"selection": "solid_selection", "material": "Al 7075-T6"}
            ]),
        );

        let output = selection_list_json(&scene);
        assert_eq!(output["selections"][0]["resolved"].as_bool(), Some(true));
        assert_eq!(
            output["selections"][0]["material"].as_str(),
            Some("Al 7075-T6")
        );
        assert!(output["selections"][0]["reason"].is_null());
        assert_eq!(output["selections"][1]["resolved"].as_bool(), Some(false));
        let reason = output["selections"][1]["reason"].as_str().unwrap();
        assert!(!reason.is_empty());
        assert!(reason.contains("main_wing"));
        assert!(output["selections"][1]["material"].is_null());
        assert_eq!(
            output["material_assignments"],
            serde_json::json!([
                {"selection": "solid_selection", "material": "Al 7075-T6"}
            ])
        );
    }
}
