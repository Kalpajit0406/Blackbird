//! Native design-study representation (v2.md Workstream B1).
//!
//! A design study is a separate JSON document that references a base scene and
//! varies a named set of geometry parameters on the assembly that scene carries,
//! through the one builder every consumer already reads:
//! [`ComponentParams::Wing`](crate::aircraft::ComponentParams).
//!
//! What lives here is only the *document* and its rules:
//!
//! - [`DesignVariable`] — a named parameter with its owning component, field,
//!   unit, inclusive bounds and baseline value;
//! - [`DesignStudy`] — base scene reference, variable list, sampling plan
//!   (one-variable-at-a-time sweep or Latin hypercube), deterministic seed,
//!   requested outputs and an optional solver / operating-point override;
//! - [`validate_study`] and [`validate_sample_geometry`] — the named constraints
//!   and blockers. Variable bounds must sit inside the domain the owning CAD
//!   loft and VLM lattice accept (each refusal names the field, the bound and
//!   the domain), a baseline must equal the base scene's own value, and a
//!   sampled wing must stay a real wing (`tip_chord_m <= root_chord_m`, finite
//!   positive sizes, angles inside the solver band);
//! - [`set_design_parameter`] / [`design_parameter_value`] — the single mutation
//!   and read path from parameter name to the assembly field. CAD
//!   (`blackbird-cad::build_wing`), the VLM (`aircraft_to_vlm_config`,
//!   `aircraft_wing_stations`) and the viewport (`display_wing`) already read
//!   the same `ComponentParams::Wing`, so a value written here is the one
//!   geometry all of them see.
//!
//! The study *runner* lives one layer up in `blackbird-script`
//! (`design_study::run_design_study_file`): it samples, applies the parameters,
//! preflights each sample, solves through `run_scene` and records parameters,
//! derived geometry, the receipt and output hashes. The CLI, MCP and Rune
//! adapters all call that one function.
//!
//! The study is deliberately not a field of [`CaseScene`](crate::scene::CaseScene):
//! a scene file is a single run, and adding a document type to the scene would
//! change nothing in any existing scene's canonical hash but would blur the
//! one-scene-one-run contract. The base scene keeps its hash; every sample's
//! scene hash is the hash of the concrete scene that was solved.
//!
//! Honest limit of this slice: only the first wing's planform fields that the
//! VLM station lattice consumes are design fields (`WING_DESIGN_FIELDS`).
//! Fuselage, nacelle, engine and propeller numbers are not consumed by the VLM,
//! so a variable naming one is refused with `design_field_not_consumed` rather
//! than solving a study whose geometry never reached the solver.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::aircraft::{AircraftAssembly, ComponentParams};
use crate::preflight::{WING_DIHEDRAL_BAND_DEG, WING_SWEEP_BAND_DEG};
use crate::scene::{CaseScene, OperatingPoint, SceneError, SolverChoice, MAX_WING_DIMENSION_M};

/// Schema version of a design-study document.
pub const DESIGN_STUDY_SCHEMA_VERSION: &str = "0.1.0";

/// Hard cap on the number of samples one study may ask for.
///
/// A study is a batch of full solves; past this the caller is asking for a
/// sweep nobody can read back in one JSON report. Refused by name, never
/// clamped.
pub const MAX_DESIGN_SAMPLES: usize = 4096;

/// Hard cap on sweep levels per variable.
pub const MAX_SWEEP_LEVELS: usize = 100;

/// A wing parameter a design variable may set, with the unit and the domain the
/// owning builders accept.
///
/// The domains are the solver's and the CAD loft's own bands, not new numbers:
/// `span_m`/`root_chord_m`/`tip_chord_m` mirror `MAX_WING_DIMENSION_M` and the
/// positive-size check (`bad_aircraft_wing` in preflight and
/// `WingParams::validate` in `blackbird-cad`), `sweep_deg`/`dihedral_deg` are
/// `WING_SWEEP_BAND_DEG`/`WING_DIHEDRAL_BAND_DEG` (the VLM's station-lattice
/// band), and `thickness_ratio` is the CAD loft's `0.02..=0.40`.
#[derive(Debug, Clone, Copy)]
pub struct DesignField {
    /// Field name on `ComponentParams::Wing`, e.g. `"span_m"`.
    pub name: &'static str,
    /// Unit string a variable for this field must state.
    pub unit: &'static str,
    /// Lower domain bound.
    pub min: f64,
    /// Upper domain bound.
    pub max: f64,
    /// Whether `min` itself is a legal value.
    pub min_inclusive: bool,
    /// Whether `max` itself is a legal value.
    pub max_inclusive: bool,
    /// Why the domain is what it is (named in the refusal).
    pub domain_note: &'static str,
}

impl DesignField {
    /// Whether `value` lies in this field's legal domain.
    pub fn contains(&self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let above_min = if self.min_inclusive {
            value >= self.min
        } else {
            value > self.min
        };
        let below_max = if self.max_inclusive {
            value <= self.max
        } else {
            value < self.max
        };
        above_min && below_max
    }
}

/// Every field a design variable may set, in the order reports list them.
///
/// Only fields consumed by the VLM station lattice are here: the lattice reads
/// span, chords, sweep, dihedral and thickness (thickness for the CAD body the
/// view and `aircraft build` write, not the lattice itself, which is a
/// zero-thickness sheet). A fuselage length or an engine position does not
/// change any VLM coefficient, so a variable naming one is refused.
pub const WING_DESIGN_FIELDS: &[DesignField] = &[
    DesignField {
        name: "span_m",
        unit: "m",
        min: 0.0,
        max: MAX_WING_DIMENSION_M,
        min_inclusive: false,
        max_inclusive: true,
        domain_note: "span must be positive and at most MAX_WING_DIMENSION_M = 1e6 m \
                      (preflight bad_aircraft_wing / VLM MAX_VLM_DIMENSION_M)",
    },
    DesignField {
        name: "root_chord_m",
        unit: "m",
        min: 0.0,
        max: MAX_WING_DIMENSION_M,
        min_inclusive: false,
        max_inclusive: true,
        domain_note: "root chord must be positive and at most MAX_WING_DIMENSION_M = 1e6 m \
                      (preflight bad_aircraft_wing / VLM MAX_VLM_DIMENSION_M)",
    },
    DesignField {
        name: "tip_chord_m",
        unit: "m",
        min: 0.0,
        max: MAX_WING_DIMENSION_M,
        min_inclusive: false,
        max_inclusive: true,
        domain_note: "tip chord must be positive and at most MAX_WING_DIMENSION_M = 1e6 m \
                      (preflight bad_aircraft_wing / VLM MAX_VLM_DIMENSION_M)",
    },
    DesignField {
        name: "sweep_deg",
        unit: "deg",
        min: WING_SWEEP_BAND_DEG.0,
        max: WING_SWEEP_BAND_DEG.1,
        min_inclusive: true,
        max_inclusive: true,
        domain_note: "sweep must lie in the VLM station-lattice band (-45, 45) deg; past it \
                      the bound-vortex force projection is not the Kutta-Joukowski force",
    },
    DesignField {
        name: "dihedral_deg",
        unit: "deg",
        min: WING_DIHEDRAL_BAND_DEG.0,
        max: WING_DIHEDRAL_BAND_DEG.1,
        min_inclusive: true,
        max_inclusive: true,
        domain_note: "dihedral must lie in the VLM station-lattice band (-20, 20) deg; the \
                      lattice keeps lift vertical and does not model the sideways component",
    },
    DesignField {
        name: "thickness_ratio",
        unit: "1",
        min: 0.02,
        max: 0.40,
        min_inclusive: true,
        max_inclusive: true,
        domain_note: "thickness ratio must lie in the CAD wing loft band 0.02..=0.40 \
                      (preflight bad_aircraft_wing / blackbird-cad WingParams::validate)",
    },
];

/// Look up a design field by name.
pub fn design_field(name: &str) -> Option<&'static DesignField> {
    WING_DESIGN_FIELDS.iter().find(|f| f.name == name)
}

/// The outputs a study requests when its document does not list any.
pub const DEFAULT_DESIGN_OUTPUTS: &[&str] = &["cl", "cdi", "cm_le"];

/// Every output name a study may request, with where the runner reads it from
/// the solved scene's results JSON.
///
/// All of them live under the VLM results block; an output a solver does not
/// produce is refused at validation, never written as `null`.
pub const DESIGN_OUTPUT_KEYS: &[(&str, &str)] = &[
    ("cl", "vlm.cl"),
    ("cdi", "vlm.cdi"),
    ("cm_le", "vlm.cm_le"),
    ("aspect_ratio", "vlm.aspect_ratio"),
    ("s_ref_m2", "vlm.s_ref_m2"),
    ("spanwise_y", "vlm.spanwise_y"),
    ("spanwise_cl", "vlm.spanwise_cl"),
];

fn default_design_outputs() -> Vec<String> {
    DEFAULT_DESIGN_OUTPUTS
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// One parameterised geometry variable of a design study.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DesignVariable {
    /// Unique variable name used as the key in a sample's `parameters` map.
    pub name: String,
    /// Owning component in the base scene's `aircraft` assembly (a wing).
    pub component: String,
    /// Wing field this variable sets, one of [`WING_DESIGN_FIELDS`].
    pub field: String,
    /// Unit of the variable; must match the field's own unit.
    pub unit: String,
    /// Inclusive lower and upper bound, `[min, max]`, in the field's unit.
    pub bounds: [f64; 2],
    /// Baseline (nominal) value; must equal the base scene's own value.
    pub baseline: f64,
}

/// How a study samples its variables.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DesignSampling {
    /// One variable at a time: the baseline design plus, for each variable in
    /// turn, `levels` evenly spaced values from its lower to its upper bound
    /// inclusive (the other variables at their baseline).
    Sweep { levels: usize },
    /// Latin hypercube over the variable bounds in the study's variable order,
    /// deterministic from the study seed (`blackbird_opt::latin_hypercube_sample`).
    LatinHypercube { samples: usize },
}

/// A named design-study refusal (validation, geometry constraint, or a refused
/// sample). Codes are stable strings; messages name the field and the fix.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DesignIssue {
    /// Machine-readable code, e.g. `design_bound_outside_domain`.
    pub code: String,
    /// Human-readable message naming the variable/field and the fix.
    pub message: String,
}

/// Errors from parsing a design-study document.
#[derive(Debug, Error)]
pub enum DesignStudyError {
    #[error("design-study JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("design-study schema_version '{0}' is not supported (max supported '{DESIGN_STUDY_SCHEMA_VERSION}')")]
    UnsupportedSchemaVersion(String),
    #[error("design-study document has no schema_version field")]
    MissingSchemaVersion,
}

/// A design-study document (v2.md B1).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DesignStudy {
    /// Document schema version; must be [`DESIGN_STUDY_SCHEMA_VERSION`].
    pub schema_version: String,
    /// Study name; must be non-empty.
    pub name: String,
    /// Path to the base scene, resolved relative to the study file's directory.
    pub base_scene: String,
    /// Geometry variables, all targeting wing components of the base scene.
    pub variables: Vec<DesignVariable>,
    /// Sampling plan.
    pub sampling: DesignSampling,
    /// Deterministic sampling seed.
    #[serde(default)]
    pub seed: u64,
    /// Requested outputs, one of [`DESIGN_OUTPUT_KEYS`]. Absent = `cl,cdi,cm_le`.
    #[serde(default = "default_design_outputs")]
    pub outputs: Vec<String>,
    /// Solver every sample is solved with; absent = the base scene's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<SolverChoice>,
    /// Operating point every sample is solved at; absent = the base scene's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operating_point: Option<OperatingPoint>,
}

impl DesignStudy {
    /// Parses a study document, refusing an unknown or missing schema version
    /// before deserializing the body.
    pub fn from_json_str(raw: &str) -> Result<Self, DesignStudyError> {
        let val: serde_json::Value = serde_json::from_str(raw)?;
        let version = val
            .get("schema_version")
            .and_then(|v| v.as_str())
            .ok_or(DesignStudyError::MissingSchemaVersion)?;
        if version != DESIGN_STUDY_SCHEMA_VERSION {
            return Err(DesignStudyError::UnsupportedSchemaVersion(
                version.to_string(),
            ));
        }
        Ok(serde_json::from_value(val)?)
    }
}

fn issue(code: &str, message: impl Into<String>) -> DesignIssue {
    DesignIssue {
        code: code.to_string(),
        message: message.into(),
    }
}

/// Reads one wing field from an assembly component.
///
/// `None` when there is no such component, it is not a wing, or the field is not
/// one of [`WING_DESIGN_FIELDS`].
pub fn design_parameter_value(
    assembly: &AircraftAssembly,
    component: &str,
    field: &str,
) -> Option<f64> {
    let comp = assembly.components.iter().find(|c| c.name == component)?;
    let ComponentParams::Wing {
        span_m,
        root_chord_m,
        tip_chord_m,
        thickness_ratio,
        sweep_deg,
        dihedral_deg,
        ..
    } = &comp.params
    else {
        return None;
    };
    match field {
        "span_m" => Some(*span_m),
        "root_chord_m" => Some(*root_chord_m),
        "tip_chord_m" => Some(*tip_chord_m),
        "sweep_deg" => Some(*sweep_deg),
        "dihedral_deg" => Some(*dihedral_deg),
        "thickness_ratio" => Some(*thickness_ratio),
        _ => None,
    }
}

/// Writes one wing field on an assembly component — the single mutation path
/// a design study (or any other parameter sweep) applies geometry through.
///
/// Refuses an unknown component, a non-wing component, an unknown field and a
/// non-finite value by name; it does not decide domain validity (that is
/// [`validate_sample_geometry`] and preflight's job, and a refusal there names
/// the sample's parameter values).
pub fn set_design_parameter(
    assembly: &mut AircraftAssembly,
    component: &str,
    field: &str,
    value: f64,
) -> Result<(), DesignIssue> {
    if design_field(field).is_none() {
        return Err(issue(
            "design_unknown_field",
            format!(
                "field '{field}' is not a design field; the VLM geometry authority \
                 consumes only {}",
                WING_DESIGN_FIELDS
                    .iter()
                    .map(|f| f.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    if !value.is_finite() {
        return Err(issue(
            "design_non_finite_value",
            format!(
                "component '{component}' field '{field}' was given the non-finite value \
                 {value}; a parameter must be a finite number"
            ),
        ));
    }
    let comp = assembly
        .components
        .iter_mut()
        .find(|c| c.name == component)
        .ok_or_else(|| {
            issue(
                "design_unknown_component",
                format!(
                    "component '{component}' is not in aircraft assembly '{}'; name a \
                     component that exists in the base scene",
                    assembly.name
                ),
            )
        })?;
    let ComponentParams::Wing {
        span_m,
        root_chord_m,
        tip_chord_m,
        thickness_ratio,
        sweep_deg,
        dihedral_deg,
        ..
    } = &mut comp.params
    else {
        return Err(issue(
            "design_field_not_consumed",
            format!(
                "component '{component}' is not a wing component; only wing planform \
                 fields ({}) are consumed by the VLM solve, so a parameter on another \
                 component would not change any coefficient",
                WING_DESIGN_FIELDS
                    .iter()
                    .map(|f| f.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    };
    match field {
        "span_m" => *span_m = value,
        "root_chord_m" => *root_chord_m = value,
        "tip_chord_m" => *tip_chord_m = value,
        "sweep_deg" => *sweep_deg = value,
        "dihedral_deg" => *dihedral_deg = value,
        "thickness_ratio" => *thickness_ratio = value,
        _ => unreachable!("field was checked against WING_DESIGN_FIELDS above"),
    }
    Ok(())
}

/// Checks the first wing of a concrete assembly against the named geometry
/// constraints.
///
/// This is the per-sample check the runner calls after applying parameters and
/// before solving: a wing that is not a finite positive planform, whose tip
/// chord exceeds its root chord (the CAD loft refuses that; the lattice would
/// happily integrate a forward-widening plank), whose angles lie outside the
/// solver's band, or whose thickness lies outside the loft band is refused by
/// name. `issues` is empty for a usable wing.
pub fn validate_sample_geometry(assembly: &AircraftAssembly) -> Vec<DesignIssue> {
    let mut issues = Vec::new();
    let Some(wing) = assembly.first_wing() else {
        issues.push(issue(
            "design_no_wing",
            format!(
                "assembly '{}' has no wing component; a design study over the VLM needs one",
                assembly.name
            ),
        ));
        return issues;
    };
    let ComponentParams::Wing {
        span_m,
        root_chord_m,
        tip_chord_m,
        thickness_ratio,
        sweep_deg,
        dihedral_deg,
        ..
    } = &wing.params
    else {
        issues.push(issue(
            "design_no_wing",
            format!("component '{}' has kind wing but wing params", wing.name),
        ));
        return issues;
    };
    for (field, value) in [
        ("span_m", *span_m),
        ("root_chord_m", *root_chord_m),
        ("tip_chord_m", *tip_chord_m),
        ("sweep_deg", *sweep_deg),
        ("dihedral_deg", *dihedral_deg),
        ("thickness_ratio", *thickness_ratio),
    ] {
        let def = design_field(field).expect("every checked field is a design field");
        if !def.contains(value) {
            issues.push(issue(
                "design_bad_geometry",
                format!(
                    "wing '{}' {field} is {value}: {}. Set the variable bounds so every \
                     sampled value stays inside the domain",
                    wing.name, def.domain_note
                ),
            ));
        }
    }
    if *tip_chord_m > *root_chord_m {
        issues.push(issue(
            "design_degenerate_wing",
            format!(
                "wing '{}' tip_chord_m {tip_chord_m} exceeds root_chord_m {root_chord_m}: \
                 the CAD wing loft refuses a tip wider than the root; constrain the \
                 variables so tip_chord_m <= root_chord_m at every sample",
                wing.name
            ),
        ));
    }
    issues
}

/// Validates a design study against the base scene it references, before any
/// sample is built or solved. Every problem is returned (not only the first)
/// with a stable code; an empty list means the study can be sampled safely.
///
/// Geometry constraints ("what a valid wing is") and document constraints
/// ("what a valid study is") are both here so `scene validate`-style refusal
/// happens before a solve, never halfway through a batch.
pub fn validate_study(study: &DesignStudy, base_scene: &CaseScene) -> Vec<DesignIssue> {
    let mut issues = Vec::new();
    if study.name.trim().is_empty() {
        issues.push(issue(
            "design_empty_name",
            "study name must be non-empty: give the study a name",
        ));
    }
    if study.base_scene.trim().is_empty() {
        issues.push(issue(
            "design_empty_base_scene",
            "base_scene must name the scene file the study varies, relative to the study file",
        ));
    }
    if studio_solver_not_consumed(study, base_scene) {
        let effective = study
            .solver
            .as_ref()
            .cloned()
            .unwrap_or_else(|| base_scene.solver.clone());
        issues.push(issue(
            "design_solver_not_consumed",
            format!(
                "the study resolves to the '{}' solver; design-study geometry parameters \
                 reach the VLM station lattice only (solver.kind = vlm), so a study over \
                 '{}' would solve a batch whose parameters never reached the solver",
                effective.name(),
                effective.name()
            ),
        ));
    }
    // The base scene itself must be admissible: a study that varies a wing on a
    // scene preflight already refuses would fail every sample for the base
    // scene's reason.
    let base_report = crate::preflight::preflight(base_scene);
    if !base_report.ok {
        let codes: Vec<String> = base_report
            .blockers
            .iter()
            .map(|b| format!("{}: {}", b.code, b.message))
            .collect();
        issues.push(issue(
            "design_base_scene_invalid",
            format!(
                "base scene '{}' fails preflight with {} blocker(s): {}",
                base_scene.case_name,
                codes.len(),
                codes.join("; ")
            ),
        ));
    }
    let Some(aircraft) = &base_scene.aircraft else {
        issues.push(issue(
            "design_no_aircraft",
            "base scene has no aircraft assembly: a design study varies named components \
             of scene.aircraft; add the assembly to the base scene",
        ));
        return issues;
    };
    if study.variables.is_empty() {
        issues.push(issue(
            "design_no_variables",
            "design study lists no variables: declare at least one with component, field, \
             unit, bounds and baseline",
        ));
    }
    let mut seen_names: Vec<&str> = Vec::new();
    let mut seen_targets: Vec<(&str, &str)> = Vec::new();
    for var in &study.variables {
        if var.name.trim().is_empty() {
            issues.push(issue(
                "design_empty_variable_name",
                "a variable has an empty name: every variable needs a unique non-empty name",
            ));
        } else if seen_names.contains(&var.name.as_str()) {
            issues.push(issue(
                "design_duplicate_variable",
                format!("variable name '{}' is declared more than once", var.name),
            ));
        } else {
            seen_names.push(&var.name);
        }
        let Some(comp) = aircraft.components.iter().find(|c| c.name == var.component) else {
            issues.push(issue(
                "design_unknown_component",
                format!(
                    "variable '{}' names component '{}' which is not in aircraft assembly \
                     '{}'; base scene components are: {}",
                    var.name,
                    var.component,
                    aircraft.name,
                    aircraft
                        .components
                        .iter()
                        .map(|c| c.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
            continue;
        };
        let Some(def) = design_field(&var.field) else {
            issues.push(issue(
                "design_unknown_field",
                format!(
                    "variable '{}' sets field '{}': only wing planform fields are design \
                     fields ({})",
                    var.name,
                    var.field,
                    WING_DESIGN_FIELDS
                        .iter()
                        .map(|f| f.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
            continue;
        };
        if !matches!(comp.params, ComponentParams::Wing { .. }) {
            issues.push(issue(
                "design_field_not_consumed",
                format!(
                    "variable '{}' sets {} on component '{}' which is not a wing; only the \
                     first wing's planform fields are consumed by the VLM solve",
                    var.name,
                    def.name,
                    var.component
                ),
            ));
            continue;
        }
        if var.unit != def.unit {
            issues.push(issue(
                "design_unit_mismatch",
                format!(
                    "variable '{}' states unit '{}' but {} is in '{}'",
                    var.name, var.unit, def.name, def.unit
                ),
            ));
        }
        if seen_targets.contains(&(var.component.as_str(), def.name)) {
            issues.push(issue(
                "design_duplicate_target",
                format!(
                    "two variables set component '{}' field '{}'; give each field one \
                     variable",
                    var.component, def.name
                ),
            ));
        } else {
            seen_targets.push((&var.component, def.name));
        }
        let [lo, hi] = var.bounds;
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            issues.push(issue(
                "design_bad_bounds",
                format!(
                    "variable '{}' bounds [{lo}, {hi}] are not a finite interval with \
                     max > min",
                    var.name
                ),
            ));
        } else {
            for (end, value) in [("lower", lo), ("upper", hi)] {
                if !def.contains(value) {
                    issues.push(issue(
                        "design_bound_outside_domain",
                        format!(
                            "variable '{}' {end} bound {value} is outside the domain of \
                             {}: {}. Narrow the bounds to the builder's band",
                            var.name, def.name, def.domain_note
                        ),
                    ));
                }
            }
            if !var.baseline.is_finite() || var.baseline < lo || var.baseline > hi {
                issues.push(issue(
                    "design_baseline_outside_bounds",
                    format!(
                        "variable '{}' baseline {} is outside its own bounds [{lo}, {hi}]",
                        var.name, var.baseline
                    ),
                ));
            }
        }
        if let Some(actual) = design_parameter_value(aircraft, &var.component, def.name) {
            let scale = 1.0 + actual.abs();
            if !var.baseline.is_finite() || (var.baseline - actual).abs() > 1e-9 * scale {
                issues.push(issue(
                    "design_baseline_mismatch",
                    format!(
                        "variable '{}' baseline {} disagrees with base scene component '{}' \
                         field {} = {actual}; state the base scene's own value so the \
                         baseline sample is the base scene",
                        var.name, var.baseline, var.component, def.name
                    ),
                ));
            }
            if !def.contains(actual) {
                issues.push(issue(
                    "design_bad_geometry",
                    format!(
                        "base scene component '{}' field {} = {actual} is already outside \
                         its domain: {}",
                        var.component, def.name, def.domain_note
                    ),
                ));
            }
            // Cross-field constraint that is fixed for the whole study: a tip
            // chord bound above a root chord that is not itself a variable
            // makes some or every sample a wing the CAD loft refuses. When both
            // are variables, `validate_sample_geometry` refuses the offending
            // samples individually.
            if def.name == "tip_chord_m"
                && var.bounds[1] > actual_root(aircraft, &var.component)
                && !root_is_a_variable(study, &var.component)
            {
                issues.push(issue(
                    "design_degenerate_wing",
                    format!(
                        "variable '{}' allows tip_chord_m {} above the fixed root_chord_m \
                         {}; the CAD loft refuses a tip wider than the root. Cap the bound \
                         at the root chord or make root_chord_m a variable too",
                        var.name,
                        var.bounds[1],
                        actual_root(aircraft, &var.component)
                    ),
                ));
            }
        }
    }
    match &study.sampling {
        DesignSampling::Sweep { levels } => {
            if !(2..=MAX_SWEEP_LEVELS).contains(levels) {
                issues.push(issue(
                    "design_bad_sampling",
                    format!(
                        "sweep levels is {levels}: a sweep needs at least 2 levels (a value \
                         and an endpoint) and at most {MAX_SWEEP_LEVELS}; use \
                         latin_hypercube for a larger design"
                    ),
                ));
            } else {
                let total = 1usize.saturating_add(study.variables.len().saturating_mul(*levels));
                if total > MAX_DESIGN_SAMPLES {
                    issues.push(issue(
                        "design_too_many_samples",
                        format!(
                            "sweep of {} variables at {levels} levels needs {total} samples, \
                             above MAX_DESIGN_SAMPLES = {MAX_DESIGN_SAMPLES}; lower the \
                             level count or split the study",
                            study.variables.len()
                        ),
                    ));
                }
            }
        }
        DesignSampling::LatinHypercube { samples } => {
            if *samples == 0 || *samples > MAX_DESIGN_SAMPLES {
                issues.push(issue(
                    "design_bad_sampling",
                    format!(
                        "latin_hypercube samples is {samples}: set it between 1 and \
                         MAX_DESIGN_SAMPLES = {MAX_DESIGN_SAMPLES}"
                    ),
                ));
            }
        }
    }
    if study.outputs.is_empty() {
        issues.push(issue(
            "design_no_outputs",
            format!(
                "outputs is empty: request at least one of {}",
                DESIGN_OUTPUT_KEYS
                    .iter()
                    .map(|(k, _)| *k)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    for out in &study.outputs {
        if !DESIGN_OUTPUT_KEYS.iter().any(|(k, _)| k == out) {
            issues.push(issue(
                "design_unknown_output",
                format!(
                    "requested output '{out}' is not one the study runner reads; known \
                     outputs: {}",
                    DESIGN_OUTPUT_KEYS
                        .iter()
                        .map(|(k, _)| *k)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }
    }
    issues
}

/// Whether the study's effective solver is one the geometry parameters reach.
fn studio_solver_not_consumed(study: &DesignStudy, base_scene: &CaseScene) -> bool {
    let effective = study
        .solver
        .as_ref()
        .unwrap_or(&base_scene.solver);
    !matches!(effective, SolverChoice::Vlm { .. })
}

fn actual_root(aircraft: &AircraftAssembly, component: &str) -> f64 {
    design_parameter_value(aircraft, component, "root_chord_m").unwrap_or(f64::NAN)
}

fn root_is_a_variable(study: &DesignStudy, component: &str) -> bool {
    study
        .variables
        .iter()
        .any(|v| v.component == component && v.field == "root_chord_m")
}

/// Convenience: parse a base scene from JSON text through the scene's own
/// version gate (kept here so the runner and tests share one call).
pub fn parse_base_scene(raw: &str) -> Result<CaseScene, SceneError> {
    CaseScene::from_json_str(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trainer_scene() -> CaseScene {
        let raw = r#"{
            "schema_version": "0.1.0",
            "case_name": "study_fixture",
            "operating_point": {"angle_of_attack_deg": 5.0, "reynolds_number": 1000000.0},
            "solver": {"kind": "vlm"},
            "aircraft": {
                "name": "trainer",
                "components": [
                    {
                        "name": "main_wing",
                        "kind": "wing",
                        "params": {
                            "kind": "wing",
                            "span_m": 10.0,
                            "root_chord_m": 1.5,
                            "tip_chord_m": 1.0,
                            "thickness_ratio": 0.12,
                            "span_stations": 9,
                            "chord_points": 24
                        }
                    }
                ]
            }
        }"#;
        CaseScene::from_json_str(raw).unwrap()
    }

    fn base_study() -> DesignStudy {
        DesignStudy {
            schema_version: DESIGN_STUDY_SCHEMA_VERSION.to_string(),
            name: "span_sweep".to_string(),
            base_scene: "scene.json".to_string(),
            variables: vec![DesignVariable {
                name: "span".to_string(),
                component: "main_wing".to_string(),
                field: "span_m".to_string(),
                unit: "m".to_string(),
                bounds: [8.0, 12.0],
                baseline: 10.0,
            }],
            sampling: DesignSampling::Sweep { levels: 3 },
            seed: 0,
            outputs: default_design_outputs(),
            solver: None,
            operating_point: None,
        }
    }

    #[test]
    fn a_clean_study_validates_and_the_base_scene_parses() {
        let scene = trainer_scene();
        let study = base_study();
        assert!(validate_study(&study, &scene).is_empty());
        let round = DesignStudy::from_json_str(&serde_json::to_string(&study).unwrap()).unwrap();
        assert_eq!(round, study);
    }

    #[test]
    fn unknown_schema_versions_are_refused_by_name() {
        let err = DesignStudy::from_json_str(
            r#"{"schema_version":"9.9.9","name":"x","base_scene":"s.json","variables":[],"sampling":{"kind":"sweep","levels":2}}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("9.9.9"), "{err}");
        let err = DesignStudy::from_json_str(r#"{"name":"x"}"#).unwrap_err();
        assert!(matches!(err, DesignStudyError::MissingSchemaVersion), "{err}");
    }

    #[test]
    fn every_document_rule_names_its_code() {
        let scene = trainer_scene();
        let mut study = base_study();
        study.name = "".to_string();
        study.variables[0].name = "bad".to_string();
        study.variables[0].component = "ghost_wing".to_string();
        study.variables.push(DesignVariable {
            name: "fus_len".to_string(),
            component: "main_wing".to_string(),
            field: "length_m".to_string(),
            unit: "m".to_string(),
            bounds: [1.0, 2.0],
            baseline: 1.5,
        });
        study.outputs = vec!["cl".to_string(), "cd".to_string()];
        study.sampling = DesignSampling::Sweep { levels: 1 };
        let codes: Vec<String> = validate_study(&study, &scene)
            .into_iter()
            .map(|i| i.code)
            .collect();
        for want in [
            "design_empty_name",
            "design_unknown_component",
            "design_unknown_field",
            "design_bad_sampling",
            "design_unknown_output",
        ] {
            assert!(codes.contains(&want.to_string()), "missing {want}: {codes:?}");
        }
    }

    #[test]
    fn bounds_outside_the_builder_domain_and_baseline_mismatch_are_refused() {
        let scene = trainer_scene();
        let mut study = base_study();
        study.variables[0].field = "thickness_ratio".to_string();
        study.variables[0].unit = "1".to_string();
        study.variables[0].bounds = [0.01, 0.50];
        // baseline is still 10.0: outside the bounds and not the base value
        let codes: Vec<String> = validate_study(&study, &scene)
            .into_iter()
            .map(|i| i.code)
            .collect();
        assert!(codes.contains(&"design_bound_outside_domain".to_string()), "{codes:?}");
        assert!(codes.contains(&"design_baseline_outside_bounds".to_string()), "{codes:?}");
        assert!(codes.contains(&"design_baseline_mismatch".to_string()), "{codes:?}");

        study.variables[0].bounds = [0.02, 0.40];
        study.variables[0].baseline = 0.12;
        let codes: Vec<String> = validate_study(&study, &scene)
            .into_iter()
            .map(|i| i.code)
            .collect();
        assert!(
            !codes.iter().any(|c| c.starts_with("design_bound") || c == "design_baseline_mismatch"),
            "clean thickness study refused: {codes:?}"
        );
    }

    #[test]
    fn a_wrong_unit_and_a_non_vlm_solver_are_refused() {
        let scene = trainer_scene();
        let mut study = base_study();
        study.variables[0].unit = "deg".to_string();
        study.solver = Some(SolverChoice::Panel2d);
        let codes: Vec<String> = validate_study(&study, &scene)
            .into_iter()
            .map(|i| i.code)
            .collect();
        assert!(codes.contains(&"design_unit_mismatch".to_string()), "{codes:?}");
        assert!(codes.contains(&"design_solver_not_consumed".to_string()), "{codes:?}");
    }

    #[test]
    fn a_tip_chord_bound_above_a_fixed_root_is_a_degenerate_wing() {
        let scene = trainer_scene();
        let mut study = base_study();
        study.variables[0].field = "tip_chord_m".to_string();
        study.variables[0].unit = "m".to_string();
        study.variables[0].bounds = [0.8, 1.8];
        study.variables[0].baseline = 1.0;
        let issues = validate_study(&study, &scene);
        assert!(
            issues.iter().any(|i| i.code == "design_degenerate_wing"),
            "{issues:?}"
        );
    }

    #[test]
    fn set_parameter_is_the_one_mutation_path_and_refuses_bad_targets() {
        let scene = trainer_scene();
        let mut assembly = scene.aircraft.clone().unwrap();
        set_design_parameter(&mut assembly, "main_wing", "span_m", 12.5).unwrap();
        assert_eq!(
            design_parameter_value(&assembly, "main_wing", "span_m"),
            Some(12.5)
        );
        set_design_parameter(&mut assembly, "main_wing", "sweep_deg", 15.0).unwrap();
        let g = assembly.wing_derived_geometry().unwrap();
        assert!((g.tip_x_offset_m - 6.25 * 15f64.to_radians().tan()).abs() < 1e-12);

        let err = set_design_parameter(&mut assembly, "main_wing", "span_m", f64::NAN).unwrap_err();
        assert_eq!(err.code, "design_non_finite_value");
        let err = set_design_parameter(&mut assembly, "ghost", "span_m", 1.0).unwrap_err();
        assert_eq!(err.code, "design_unknown_component");
        let err = set_design_parameter(&mut assembly, "main_wing", "length_m", 1.0).unwrap_err();
        assert_eq!(err.code, "design_unknown_field");

        // A degenerate wing named by the per-sample check.
        let mut bad = scene.aircraft.clone().unwrap();
        set_design_parameter(&mut bad, "main_wing", "tip_chord_m", 2.0).unwrap();
        let issues = validate_sample_geometry(&bad);
        assert!(
            issues.iter().any(|i| i.code == "design_degenerate_wing"),
            "{issues:?}"
        );
    }

    #[test]
    fn derived_geometry_matches_the_closed_forms() {
        let scene = trainer_scene();
        let g = scene.aircraft.as_ref().unwrap().wing_derived_geometry().unwrap();
        assert!((g.reference_area_m2 - 12.5).abs() < 1e-12);
        assert!((g.aspect_ratio - 8.0).abs() < 1e-12);
        assert!((g.taper_ratio - (1.0 / 1.5)).abs() < 1e-12);
        let lambda = 1.0 / 1.5;
        let mac = (2.0 / 3.0) * 1.5 * (1.0 + lambda + lambda * lambda) / (1.0 + lambda);
        assert!((g.mean_aerodynamic_chord_m - mac).abs() < 1e-12);
        assert!((g.mean_chord_lattice_m - 1.25).abs() < 1e-12);
        assert_eq!(g.tip_x_offset_m, 0.0);
        assert_eq!(g.tip_z_offset_m, 0.0);

        // A wing with broken numbers has no derived geometry, never a NaN one.
        let mut broken = scene.aircraft.clone().unwrap();
        set_design_parameter(&mut broken, "main_wing", "span_m", f64::INFINITY).unwrap_err();
        if let Some(ComponentParams::Wing { span_m, .. }) =
            broken.components.first_mut().map(|c| &mut c.params)
        {
            *span_m = f64::NAN;
        }
        assert!(broken.wing_derived_geometry().is_none());
    }
}
