//! The declarative UI a mod describes, and the 3D overlay it returns.
//!
//! A mod never touches `egui` or `wgpu`. It describes widgets in data and
//! the host renders them with its own code. The reason is not stylistic:
//! a mod that could hand the renderer a buffer or a texture could hand it
//! a bad one, and a DLL compiled against a different `egui` version would
//! corrupt the frame instead of failing a check.
//!
//! [`UiOverlayOutput`] is the same idea for the viewport: positions,
//! triangles, per-vertex scalars, ribbon polylines and a colour LUT, all
//! plain arrays the host validates before it uploads anything.

use serde::{Deserialize, Serialize};

/// A panel a mod contributes.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiSpec {
    pub title: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub widgets: Vec<UiWidget>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<UiAction>,
}

/// One widget. Every variant carries the `id` its value is read back
/// under, so a host never has to guess which control a value came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UiWidget {
    Label {
        text: String,
    },
    /// A multi-line report, shown in a monospace block. This is how a mod
    /// shows numbers: the host renders them, the mod cannot style them.
    MonospaceReport {
        text: String,
    },
    SliderF64 {
        id: String,
        label: String,
        min: f64,
        max: f64,
        #[serde(default)]
        step: Option<f64>,
        value: f64,
    },
    IntDrag {
        id: String,
        label: String,
        min: i64,
        max: i64,
        value: i64,
    },
    Checkbox {
        id: String,
        label: String,
        value: bool,
    },
    Select {
        id: String,
        label: String,
        options: Vec<String>,
        selected: usize,
    },
    Button {
        id: String,
        label: String,
    },
    PlotXY {
        id: String,
        label: String,
        /// `[x, y]` pairs, in the mod's own units. The host draws axes.
        points: Vec<[f64; 2]>,
    },
    Table {
        id: String,
        label: String,
        columns: Vec<String>,
        rows: Vec<Vec<String>>,
    },
}

impl UiWidget {
    /// The widget's id, when it has one.
    pub fn id(&self) -> Option<&str> {
        match self {
            UiWidget::Label { .. } | UiWidget::MonospaceReport { .. } => None,
            UiWidget::SliderF64 { id, .. }
            | UiWidget::IntDrag { id, .. }
            | UiWidget::Checkbox { id, .. }
            | UiWidget::Select { id, .. }
            | UiWidget::Button { id, .. }
            | UiWidget::PlotXY { id, .. }
            | UiWidget::Table { id, .. } => Some(id),
        }
    }
}

/// A button that calls back into a capability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiAction {
    pub id: String,
    pub label: String,
    /// Capability address to invoke, for example
    /// `mcp_tool:user.my_mod.sweep`.
    pub capability: String,
    #[serde(default)]
    pub args: serde_json::Value,
}

impl UiSpec {
    /// Refuses a spec the host cannot render, naming the field.
    ///
    /// Cheap by design — this runs on every frame a mod panel is drawn.
    pub fn validate(&self) -> Result<(), String> {
        if self.title.trim().is_empty() {
            return Err("ui_spec.title is empty".to_string());
        }
        let mut seen: Vec<&str> = Vec::new();
        for (i, w) in self.widgets.iter().enumerate() {
            if let Some(id) = w.id() {
                if id.trim().is_empty() {
                    return Err(format!("ui_spec.widgets[{i}] has an empty id"));
                }
                if seen.contains(&id) {
                    return Err(format!(
                        "ui_spec.widgets[{i}] id `{id}` is used twice: widget ids are read back \
                         by name, so they must be unique inside a panel"
                    ));
                }
                seen.push(id);
            }
            match w {
                UiWidget::SliderF64 {
                    id,
                    min,
                    max,
                    value,
                    ..
                } => {
                    if !(min.is_finite() && max.is_finite() && value.is_finite()) {
                        return Err(format!(
                            "ui_spec.widget `{id}`: min/max/value must be finite (got \
                             {min}, {max}, {value})"
                        ));
                    }
                    // Both are finite by the check above, so `>=` and
                    // "not below" are the same set: a NaN cannot reach here.
                    if min >= max {
                        return Err(format!(
                            "ui_spec.widget `{id}`: min {min} is not below max {max}"
                        ));
                    }
                }
                UiWidget::Select {
                    id,
                    options,
                    selected,
                    ..
                } => {
                    if options.is_empty() {
                        return Err(format!("ui_spec.widget `{id}`: a select needs options"));
                    }
                    if *selected >= options.len() {
                        return Err(format!(
                            "ui_spec.widget `{id}`: selected {selected} is past the {} options",
                            options.len()
                        ));
                    }
                }
                UiWidget::IntDrag {
                    id, min, max, ..
                } => {
                    if !(min < max) {
                        return Err(format!(
                            "ui_spec.widget `{id}`: min {min} is not below max {max}"
                        ));
                    }
                }
                UiWidget::Table { id, rows, .. } => {
                    let cols = match w {
                        UiWidget::Table { columns, .. } => columns.len(),
                        _ => 0,
                    };
                    for (r, row) in rows.iter().enumerate() {
                        if row.len() != cols {
                            return Err(format!(
                                "ui_spec.widget `{id}`: row {r} has {} cells but the table has \
                                 {cols} columns",
                                row.len()
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        for action in &self.actions {
            if action.capability.trim().is_empty() {
                return Err(format!(
                    "ui_spec.actions `{}` has no `capability` to invoke",
                    action.id
                ));
            }
        }
        Ok(())
    }
}

/// A 3D contribution to the viewport.
///
/// Everything is plain arrays in the view frame (x streamwise, y up,
/// z spanwise), metres. The host validates shapes before uploading: a
/// triangle index past `positions.len()` used to be a GPU fault, and is
/// now a refusal naming the index.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiOverlayOutput {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub positions: Vec<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triangles: Vec<[u32; 3]>,
    /// Per-vertex scalar, same length as `positions` when present.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scalars: Vec<f32>,
    /// Polylines: `[x, y, z]` points, split by a NaN separator is *not*
    /// how these work — each ribbon is its own array.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ribbons: Vec<Vec<[f32; 3]>>,
    /// RGBA lookup table; 0 or 256 entries, applied to `scalars`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colormap_lut: Vec<[u8; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<String>,
    /// Colour tint applied to `positions`/`triangles` when no scalars are
    /// supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<[u8; 4]>,
}

impl UiOverlayOutput {
    /// Refuses a malformed overlay, naming the first bad index.
    pub fn validate(&self) -> Result<(), String> {
        for (i, p) in self.positions.iter().enumerate() {
            if !p.iter().all(|c| c.is_finite()) {
                return Err(format!(
                    "overlay.positions[{i}] is not finite ({}, {}, {}): a non-finite vertex \
                     shears or disappears, and its scalar cannot be coloured",
                    p[0], p[1], p[2]
                ));
            }
        }
        let n = self.positions.len() as u32;
        for (i, t) in self.triangles.iter().enumerate() {
            for c in t {
                if *c >= n {
                    return Err(format!(
                        "overlay.triangles[{i}] references vertex {c} but there are only {n}"
                    ));
                }
            }
        }
        if !self.scalars.is_empty() && self.scalars.len() != self.positions.len() {
            return Err(format!(
                "overlay.scalars has {} values but positions has {}: one scalar per vertex",
                self.scalars.len(),
                self.positions.len()
            ));
        }
        if let Some(v) = self.scalars.iter().position(|s| !s.is_finite()) {
            return Err(format!("overlay.scalars[{v}] is not finite"));
        }
        if !self.colormap_lut.is_empty() && self.colormap_lut.len() != 256 {
            return Err(format!(
                "overlay.colormap_lut has {} entries: 256 (or none to use the view's own ramp)",
                self.colormap_lut.len()
            ));
        }
        for (i, r) in self.ribbons.iter().enumerate() {
            for (j, p) in r.iter().enumerate() {
                if !p.iter().all(|c| c.is_finite()) {
                    return Err(format!("overlay.ribbons[{i}][{j}] is not finite"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spec_round_trips_through_json() {
        let spec = UiSpec {
            title: "My Mod".to_string(),
            widgets: vec![
                UiWidget::Label {
                    text: "hello".to_string(),
                },
                UiWidget::SliderF64 {
                    id: "alpha".to_string(),
                    label: "Alpha".to_string(),
                    min: -10.0,
                    max: 20.0,
                    step: Some(0.5),
                    value: 4.0,
                },
                UiWidget::PlotXY {
                    id: "polar".to_string(),
                    label: "Cl vs alpha".to_string(),
                    points: vec![[0.0, 0.0], [4.0, 0.44]],
                },
            ],
            actions: vec![UiAction {
                id: "run".to_string(),
                label: "Run".to_string(),
                capability: "mcp_tool:user.m.polar".to_string(),
                args: serde_json::json!({"n": 3}),
            }],
        };
        spec.validate().unwrap();
        let text = serde_json::to_string(&spec).unwrap();
        assert!(text.contains("\"kind\":\"slider_f64\""));
        let back: UiSpec = serde_json::from_str(&text).unwrap();
        assert_eq!(back, spec);
    }

    #[test]
    fn a_bad_widget_is_refused_by_its_id() {
        let mut spec = UiSpec {
            title: "t".to_string(),
            widgets: vec![UiWidget::SliderF64 {
                id: "alpha".to_string(),
                label: "a".to_string(),
                min: 5.0,
                max: 1.0,
                step: None,
                value: 2.0,
            }],
            actions: vec![],
        };
        assert!(spec.validate().unwrap_err().contains("is not below max"));

        spec.widgets[0] = UiWidget::Checkbox {
            id: "alpha".to_string(),
            label: "a".to_string(),
            value: true,
        };
        spec.widgets.push(UiWidget::Checkbox {
            id: "alpha".to_string(),
            label: "again".to_string(),
            value: false,
        });
        assert!(spec.validate().unwrap_err().contains("used twice"));

        spec.widgets.pop();
        spec.widgets[0] = UiWidget::Select {
            id: "s".to_string(),
            label: "s".to_string(),
            options: vec!["a".to_string()],
            selected: 4,
        };
        assert!(spec.validate().unwrap_err().contains("past the 1 options"));
        spec.title = String::new();
        assert!(spec.validate().unwrap_err().contains("title is empty"));
    }

    #[test]
    fn an_overlay_with_a_dangling_index_or_a_nan_vertex_is_refused() {
        let ok = UiOverlayOutput {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            ..Default::default()
        };
        ok.validate().unwrap();

        let mut bad = ok.clone();
        bad.triangles = vec![[0, 1, 9]];
        let err = bad.validate().unwrap_err();
        assert!(err.contains("vertex 9"), "{err}");

        let mut bad = ok.clone();
        bad.positions[1] = [f32::NAN, 0.0, 0.0];
        let err = bad.validate().unwrap_err();
        assert!(err.contains("positions[1] is not finite"), "{err}");

        let mut bad = ok.clone();
        bad.scalars = vec![0.0, 1.0];
        assert!(bad.validate().unwrap_err().contains("one scalar per vertex"));

        let mut bad = ok.clone();
        bad.scalars = vec![0.0, f32::INFINITY, 0.0];
        assert!(bad.validate().unwrap_err().contains("scalars[1] is not finite"));

        let mut bad = ok.clone();
        bad.colormap_lut = vec![[0, 0, 0, 255]; 7];
        assert!(bad.validate().unwrap_err().contains("256"));
    }
}
