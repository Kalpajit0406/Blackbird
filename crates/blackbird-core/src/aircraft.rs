use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A named aircraft assembly made of one or more components.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AircraftAssembly {
    /// Assembly name. Must be non-empty.
    pub name: String,
    /// Assembly components. Must contain at least one, with unique names.
    pub components: Vec<AircraftComponent>,
}

/// One component of an aircraft assembly.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AircraftComponent {
    /// Component name. Must be non-empty and unique within the assembly.
    pub name: String,
    /// Component kind: wing, fuselage, nacelle, or engine.
    pub kind: ComponentKind,
    /// Materials-DB record name, e.g. `"Al 7075-T6"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    /// Kind-specific parameters. The variant must match `kind`.
    pub params: ComponentParams,
}

/// Kind of an aircraft component.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComponentKind {
    /// A wing component.
    Wing,
    /// A fuselage component.
    Fuselage,
    /// A nacelle component.
    Nacelle,
    /// An engine component.
    Engine,
}

/// Kind of an engine.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    /// A propeller engine.
    Propeller,
    /// A jet engine.
    Jet,
}

/// Housing numbers for an engine: same five fields as a nacelle.
/// (blackbird-cad has its own NacelleParams; this crate cannot share
/// it, so the fields are repeated here and the JSON shape matches.)
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NacelleNumbers {
    /// Housing length in metres.
    pub length_m: f64,
    /// Outer housing radius in metres.
    pub outer_radius_m: f64,
    /// Inner housing radius in metres.
    pub inner_radius_m: f64,
    /// Number of axial stations.
    pub axial_stations: usize,
    /// Number of radial points.
    pub radial_points: usize,
}

fn default_hub_radius_m() -> f64 {
    0.08
}

fn default_pitch_deg_at_75pct() -> f64 {
    22.0
}

fn default_prop_chord_m() -> f64 {
    0.06
}

/// Propeller numbers. Freestream velocity and air density are NOT
/// stored here: they come from the scene operating point + atmosphere
/// at run time. hub_radius_m, pitch_deg_at_75pct and chord_m default
/// to the PropellerConfig defaults (0.08 m, 22.0 deg, 0.06 m) when
/// omitted, so a short assembly JSON only needs radius/num_blades/rpm.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PropellerNumbers {
    /// Propeller radius in metres.
    pub radius_m: f64,
    /// Hub radius in metres.
    #[serde(default = "default_hub_radius_m")]
    pub hub_radius_m: f64,
    /// Number of blades.
    pub num_blades: usize,
    /// Rotational speed in rpm.
    pub rpm: f64,
    /// Blade pitch at 75% radius, in degrees.
    #[serde(default = "default_pitch_deg_at_75pct")]
    pub pitch_deg_at_75pct: f64,
    /// Blade chord in metres.
    #[serde(default = "default_prop_chord_m")]
    pub chord_m: f64,
}

/// Jet numbers. Recorded data only: there is no jet propwash solver.
/// A jet engine + propwash solver must error clearly in the solvers
/// crate ("propwash needs a propeller engine").
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JetNumbers {
    /// Thrust in newtons.
    pub thrust_n: f64,
    /// Exhaust velocity in metres per second.
    pub exhaust_velocity_m_s: f64,
}

/// Kind-specific parameters for an aircraft component.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComponentParams {
    /// Wing parameters.
    Wing {
        /// Wing span in metres.
        span_m: f64,
        /// Root chord in metres.
        root_chord_m: f64,
        /// Tip chord in metres.
        tip_chord_m: f64,
        /// Thickness-to-chord ratio.
        thickness_ratio: f64,
        /// Number of span stations.
        span_stations: usize,
        /// Number of chord points.
        chord_points: usize,
        /// Leading-edge sweep, degrees. Positive sweeps the tip aft. Absent in
        /// an older scene, which is an unswept wing.
        #[serde(default)]
        sweep_deg: f64,
        /// Dihedral, degrees. Positive raises the tips. Absent in an older
        /// scene, which is a flat wing.
        #[serde(default)]
        dihedral_deg: f64,
    },
    /// Fuselage parameters.
    Fuselage {
        /// Fuselage length in metres.
        length_m: f64,
        /// Maximum fuselage radius in metres.
        max_radius_m: f64,
        /// Number of axial stations.
        axial_stations: usize,
        /// Number of radial points.
        radial_points: usize,
    },
    /// Nacelle parameters.
    Nacelle {
        /// Nacelle length in metres.
        length_m: f64,
        /// Outer nacelle radius in metres.
        outer_radius_m: f64,
        /// Inner nacelle radius in metres.
        inner_radius_m: f64,
        /// Number of axial stations.
        axial_stations: usize,
        /// Number of radial points.
        radial_points: usize,
        /// Where the nacelle sits, metres, aircraft coords (x fwd, y span, z up).
        ///
        /// A nacelle declaration used to carry no position at all, so two of them
        /// would have been drawn coincident on the centreline and the view drew
        /// neither. It is optional so an old scene still parses; an assembly that
        /// states a position gets a nacelle drawn there, and one that states none
        /// is named in the view note instead of being silently omitted.
        ///
        /// Not written when absent, so an assembly that never stated one keeps
        /// its hash and its build output byte for byte.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        position: Option<[f64; 3]>,
    },
    /// Engine parameters.
    Engine {
        /// Whether this is a propeller or a jet engine.
        engine_kind: EngineKind,
        /// Engine housing numbers.
        housing: NacelleNumbers,
        /// Housing centre, metres, aircraft coords
        /// `[x_fwd, y_span, z_up]`: origin at the wing root
        /// quarter-chord on the centreline, x forward, y along the
        /// span (positive toward `engine_right` in the trainer), z
        /// up from the wing plane. It is the centre of the housing
        /// tube, not its nose, inlet or mount point: the inlet /
        /// propeller-disk plane sits at `position[0] +
        /// housing.length_m / 2` and the housing back face at
        /// `position[0] - housing.length_m / 2` (plus the CAD lip's
        /// small forward bulge). Consumers, all reading this same
        /// point: the viewport maps it to display
        /// `(0.25*root_chord - x_fwd, z_up, y_span)` and centres the
        /// housing mesh there; `aircraft build` writes the housing
        /// and disk in local frames and reports this value verbatim
        /// as `position_m`; propwash reads only `position[1]`, the
        /// spanwise centre of the slipstream (`x_fwd`/`z_up` are
        /// placement only, no solver consumes them yet). Preflight
        /// refuses a non-finite component (`bad_engine_position`).
        /// Trainer example: `[0.5, 2.5, 0.0]` with a 2 m housing is
        /// a centre 0.5 m ahead of the root quarter-chord, inlet
        /// plane 1.5 m ahead of it, back face 0.5 m behind it.
        position: [f64; 3],
        /// Required iff engine_kind is propeller; must be None for jet.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        propeller: Option<PropellerNumbers>,
        /// Required iff engine_kind is jet; must be None for propeller.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        jet: Option<JetNumbers>,
    },
}

/// Structural validation errors for an aircraft assembly.
///
/// Numeric range validation stays in blackbird-cad; these errors only
/// cover names, component presence/uniqueness, and kind/params shape.
#[derive(Debug, Error)]
pub enum AircraftError {
    /// The assembly name is empty.
    #[error("aircraft name must be non-empty")]
    EmptyName,
    /// The assembly has no components.
    #[error("aircraft must have at least one component")]
    NoComponents,
    /// A component name is empty.
    #[error("component name must be non-empty")]
    EmptyComponentName,
    /// Two components share a name.
    #[error("duplicate component name '{0}'")]
    DuplicateComponentName(String),
    /// A component's kind does not match its params variant.
    #[error("component '{0}' has kind {1:?} but params variant {2}")]
    KindParamsMismatch(String, ComponentKind, &'static str),
    /// A propeller engine does not carry exactly propeller numbers.
    #[error("propeller engine '{0}' must carry propeller numbers and no jet numbers")]
    BadPropellerEngine(String),
    /// A jet engine does not carry exactly jet numbers.
    #[error("jet engine '{0}' must carry jet numbers and no propeller numbers")]
    BadJetEngine(String),
    /// A component states a placement with a non-finite coordinate.
    ///
    /// A NaN position is not "somewhere on the airframe": it puts every vertex
    /// at NaN, the view vanishes, and the build report still says the component
    /// was placed. Refused by name, never floored to the datum.
    #[error("component '{0}' states a placement that is not a finite point: {1:?}")]
    BadPlacement(String, [f64; 3]),
}

fn params_variant_name(params: &ComponentParams) -> &'static str {
    match params {
        ComponentParams::Wing { .. } => "wing",
        ComponentParams::Fuselage { .. } => "fuselage",
        ComponentParams::Nacelle { .. } => "nacelle",
        ComponentParams::Engine { .. } => "engine",
    }
}

impl AircraftAssembly {
    /// Validate the structural shape of the assembly.
    ///
    /// Checks, in order: assembly name non-empty; at least one
    /// component; every component name non-empty; component names
    /// unique; each component's params variant matches its kind;
    /// propeller/jet number blocks match the engine kind.
    pub fn validate(&self) -> Result<(), AircraftError> {
        if self.name.is_empty() {
            return Err(AircraftError::EmptyName);
        }
        if self.components.is_empty() {
            return Err(AircraftError::NoComponents);
        }
        for component in &self.components {
            if component.name.is_empty() {
                return Err(AircraftError::EmptyComponentName);
            }
        }
        let mut seen = std::collections::HashSet::new();
        for component in &self.components {
            if !seen.insert(component.name.as_str()) {
                return Err(AircraftError::DuplicateComponentName(
                    component.name.clone(),
                ));
            }
        }
        for component in &self.components {
            let kind_matches = matches!(
                (&component.params, component.kind),
                (ComponentParams::Wing { .. }, ComponentKind::Wing)
                    | (ComponentParams::Fuselage { .. }, ComponentKind::Fuselage)
                    | (ComponentParams::Nacelle { .. }, ComponentKind::Nacelle)
                    | (ComponentParams::Engine { .. }, ComponentKind::Engine)
            );
            if !kind_matches {
                return Err(AircraftError::KindParamsMismatch(
                    component.name.clone(),
                    component.kind,
                    params_variant_name(&component.params),
                ));
            }
        }
        // A stated placement is a point in metres, and a non-finite one is not.
        for component in &self.components {
            let placement = match &component.params {
                ComponentParams::Engine { position, .. } => Some(*position),
                ComponentParams::Nacelle { position, .. } => *position,
                _ => None,
            };
            if let Some(at) = placement {
                if !at.iter().all(|c| c.is_finite()) {
                    return Err(AircraftError::BadPlacement(component.name.clone(), at));
                }
            }
        }
        for component in &self.components {
            if let ComponentParams::Engine {
                engine_kind,
                propeller,
                jet,
                ..
            } = &component.params
            {
                match *engine_kind {
                    EngineKind::Propeller => {
                        if propeller.is_none() || jet.is_some() {
                            return Err(AircraftError::BadPropellerEngine(
                                component.name.clone(),
                            ));
                        }
                    }
                    EngineKind::Jet => {
                        if jet.is_none() || propeller.is_some() {
                            return Err(AircraftError::BadJetEngine(component.name.clone()));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Return the first component with kind Wing, if any.
    pub fn first_wing(&self) -> Option<&AircraftComponent> {
        self.components
            .iter()
            .find(|component| component.kind == ComponentKind::Wing)
    }

    /// Return the first component with kind Engine, if any.
    pub fn first_engine(&self) -> Option<&AircraftComponent> {
        self.components
            .iter()
            .find(|component| component.kind == ComponentKind::Engine)
    }
}

/// The geometry the first wing component implies, derived in one place (v2.md B1).
///
/// The CAD builder (`blackbird-cad::build_wing`), the VLM station list
/// (`blackbird-solvers::aircraft::aircraft_wing_stations`) and the viewport
/// (`blackbird-ui::display_wing`) all read the same [`ComponentParams::Wing`]
/// numbers. This is the derived-quantity companion: what a receipt or a design
/// study report records beside the raw parameters.
///
/// Every number here is the formula its consumer already uses, not a new one:
///
/// - `reference_area_m2 = 0.5 * (root + tip) * span` and
///   `aspect_ratio = span^2 / S` are the lattice's own expressions
///   (`blackbird-solvers::vlm`);
/// - `mean_chord_lattice_m = S / span` is the chord the lattice's `cm_le` is
///   referenced to (`total_moment / (S * mac)` with `mac = S / span`);
/// - `mean_aerodynamic_chord_m = (2/3) c_r (1 + lambda + lambda^2) / (1 + lambda)`
///   is the Reynolds-number reference chord
///   (`blackbird-solvers::aircraft::mean_aerodynamic_chord_m`);
/// - `tip_x_offset_m = (span/2) * tan(sweep)` and
///   `tip_z_offset_m = (span/2) * tan(dihedral)` are where the leading edge
///   sits at the tip, `x = |y| * tan(sweep)`, `z = |y| * tan(dihedral)`.
///
/// A wing whose numbers are not finite or not positive has no geometry to
/// derive; `None` is returned instead of a fabricated value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WingDerivedGeometry {
    /// Wing component name.
    pub component: String,
    pub span_m: f64,
    pub root_chord_m: f64,
    pub tip_chord_m: f64,
    /// Tip-to-root chord ratio.
    pub taper_ratio: f64,
    pub sweep_deg: f64,
    pub dihedral_deg: f64,
    pub thickness_ratio: f64,
    /// Reference area the lattice uses, m^2.
    pub reference_area_m2: f64,
    /// Wing aspect ratio `b^2 / S`.
    pub aspect_ratio: f64,
    /// Mean chord the lattice references `cm_le` to (`S / b`).
    pub mean_chord_lattice_m: f64,
    /// Spanwise mean aerodynamic chord used as the Reynolds reference.
    pub mean_aerodynamic_chord_m: f64,
    /// Streamwise offset of the tip leading edge from the root leading edge, m.
    pub tip_x_offset_m: f64,
    /// Vertical offset of the tip leading edge from the root leading edge, m.
    pub tip_z_offset_m: f64,
}

impl AircraftAssembly {
    /// Derived wing geometry of the first wing component, or `None` when there
    /// is no wing or its planform is not a finite positive wing.
    pub fn wing_derived_geometry(&self) -> Option<WingDerivedGeometry> {
        let wing = self.first_wing()?;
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
            return None;
        };
        let vals = [
            *span_m,
            *root_chord_m,
            *tip_chord_m,
            *thickness_ratio,
            *sweep_deg,
            *dihedral_deg,
        ];
        if vals.iter().any(|v| !v.is_finite()) || *span_m <= 0.0 || *root_chord_m <= 0.0
            || *tip_chord_m < 0.0
        {
            return None;
        }
        let reference_area_m2 = 0.5 * (root_chord_m + tip_chord_m) * span_m;
        let aspect_ratio = span_m * span_m / reference_area_m2;
        let mean_chord_lattice_m = reference_area_m2 / span_m;
        let lambda = tip_chord_m / root_chord_m;
        let mean_aerodynamic_chord_m =
            (2.0 / 3.0) * root_chord_m * (1.0 + lambda + lambda * lambda) / (1.0 + lambda);
        let half_b = 0.5 * span_m;
        Some(WingDerivedGeometry {
            component: wing.name.clone(),
            span_m: *span_m,
            root_chord_m: *root_chord_m,
            tip_chord_m: *tip_chord_m,
            taper_ratio: lambda,
            sweep_deg: *sweep_deg,
            dihedral_deg: *dihedral_deg,
            thickness_ratio: *thickness_ratio,
            reference_area_m2,
            aspect_ratio,
            mean_chord_lattice_m,
            mean_aerodynamic_chord_m,
            tip_x_offset_m: half_b * sweep_deg.to_radians().tan(),
            tip_z_offset_m: half_b * dihedral_deg.to_radians().tan(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                    name: "fuselage".to_string(),
                    kind: ComponentKind::Fuselage,
                    material: Some("Al 6061-T6".to_string()),
                    params: ComponentParams::Fuselage {
                        length_m: 6.0,
                        max_radius_m: 0.8,
                        axial_stations: 13,
                        radial_points: 24,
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
                        position: [-1.0, -2.5, 0.0],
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

    fn wing_component(name: &str) -> AircraftComponent {
        AircraftComponent {
            name: name.to_string(),
            kind: ComponentKind::Wing,
            material: None,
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
        }
    }

    fn fuselage_component(name: &str) -> AircraftComponent {
        AircraftComponent {
            name: name.to_string(),
            kind: ComponentKind::Fuselage,
            material: None,
            params: ComponentParams::Fuselage {
                length_m: 6.0,
                max_radius_m: 0.8,
                axial_stations: 13,
                radial_points: 24,
            },
        }
    }

    fn propeller_numbers() -> PropellerNumbers {
        PropellerNumbers {
            radius_m: 0.45,
            hub_radius_m: 0.08,
            num_blades: 2,
            rpm: 4500.0,
            pitch_deg_at_75pct: 22.0,
            chord_m: 0.06,
        }
    }

    fn jet_numbers() -> JetNumbers {
        JetNumbers {
            thrust_n: 5000.0,
            exhaust_velocity_m_s: 300.0,
        }
    }

    fn engine_component(
        name: &str,
        engine_kind: EngineKind,
        propeller: Option<PropellerNumbers>,
        jet: Option<JetNumbers>,
    ) -> AircraftComponent {
        AircraftComponent {
            name: name.to_string(),
            kind: ComponentKind::Engine,
            material: None,
            params: ComponentParams::Engine {
                engine_kind,
                housing: NacelleNumbers {
                    length_m: 2.0,
                    outer_radius_m: 0.6,
                    inner_radius_m: 0.45,
                    axial_stations: 6,
                    radial_points: 24,
                },
                position: [0.0, 0.0, 0.0],
                propeller,
                jet,
            },
        }
    }

    #[test]
    fn assembly_serde_round_trips() {
        let assembly = trainer_assembly();
        let json =
            serde_json::to_string(&assembly).expect("serialization should succeed");
        assert!(json.contains("\"kind\":\"wing\""));
        let parsed: AircraftAssembly =
            serde_json::from_str(&json).expect("deserialization should succeed");
        assert_eq!(parsed, assembly);
    }

    #[test]
    fn propeller_numbers_defaults_match_propeller_config() {
        let parsed: PropellerNumbers = serde_json::from_str(
            r#"{"radius_m":0.45,"num_blades":2,"rpm":4500.0}"#,
        )
        .expect("deserialization should succeed");
        assert_eq!(parsed.hub_radius_m, 0.08);
        assert_eq!(parsed.pitch_deg_at_75pct, 22.0);
        assert_eq!(parsed.chord_m, 0.06);
    }

    #[test]
    fn validate_rejects_duplicate_names() {
        let assembly = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![wing_component("wing"), wing_component("wing")],
        };
        assert!(matches!(
            assembly.validate(),
            Err(AircraftError::DuplicateComponentName(name)) if name == "wing"
        ));
    }

    #[test]
    fn validate_rejects_empty_names() {
        let empty_assembly_name = AircraftAssembly {
            name: String::new(),
            components: vec![wing_component("wing")],
        };
        assert!(matches!(
            empty_assembly_name.validate(),
            Err(AircraftError::EmptyName)
        ));

        let empty_component_name = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![wing_component("")],
        };
        assert!(matches!(
            empty_component_name.validate(),
            Err(AircraftError::EmptyComponentName)
        ));
    }

    #[test]
    fn validate_rejects_empty_component_list() {
        let assembly = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![],
        };
        assert!(matches!(
            assembly.validate(),
            Err(AircraftError::NoComponents)
        ));
    }

    #[test]
    fn validate_rejects_kind_params_mismatch() {
        let mut component = fuselage_component("main_wing");
        component.kind = ComponentKind::Wing;
        let assembly = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![component],
        };
        assert!(matches!(
            assembly.validate(),
            Err(AircraftError::KindParamsMismatch(name, ComponentKind::Wing, "fuselage"))
                if name == "main_wing"
        ));
    }

    #[test]
    fn validate_rejects_bad_engines() {
        let propeller_with_jet = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![engine_component(
                "engine_left",
                EngineKind::Propeller,
                None,
                Some(jet_numbers()),
            )],
        };
        assert!(matches!(
            propeller_with_jet.validate(),
            Err(AircraftError::BadPropellerEngine(name)) if name == "engine_left"
        ));

        let propeller_with_both = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![engine_component(
                "engine_left",
                EngineKind::Propeller,
                Some(propeller_numbers()),
                Some(jet_numbers()),
            )],
        };
        assert!(matches!(
            propeller_with_both.validate(),
            Err(AircraftError::BadPropellerEngine(name)) if name == "engine_left"
        ));

        let jet_with_propeller = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![engine_component(
                "engine_left",
                EngineKind::Jet,
                Some(propeller_numbers()),
                None,
            )],
        };
        assert!(matches!(
            jet_with_propeller.validate(),
            Err(AircraftError::BadJetEngine(name)) if name == "engine_left"
        ));
    }

    /// A placement that is not a point is refused by name.
    ///
    /// Nothing checked the engine's `position`, so a NaN there put every housing
    /// vertex at NaN: the view went empty and the build report still claimed the
    /// component had been placed. A nacelle now states one too, so both are held
    /// to the same rule - a coordinate that is not finite is an error, never a
    /// silent fall back to the datum.
    #[test]
    fn a_non_finite_placement_is_refused_by_name() {
        let mut engine = engine_component("engine_left", EngineKind::Propeller, Some(propeller_numbers()), None);
        if let ComponentParams::Engine { position, .. } = &mut engine.params {
            *position = [0.0, f64::NAN, 0.0];
        }
        let assembly = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![engine],
        };
        match assembly.validate() {
            Err(AircraftError::BadPlacement(name, at)) => {
                assert_eq!(name, "engine_left");
                assert!(at[1].is_nan());
            }
            other => panic!("expected BadPlacement, got {other:?}"),
        }

        let nacelle = AircraftComponent {
            name: "nacelle_left".to_string(),
            kind: ComponentKind::Nacelle,
            params: ComponentParams::Nacelle {
                length_m: 2.0,
                outer_radius_m: 0.6,
                inner_radius_m: 0.45,
                axial_stations: 6,
                radial_points: 24,
                position: Some([f64::INFINITY, 0.0, 0.0]),
            },
            material: None,
        };
        let assembly = AircraftAssembly {
            name: "twin".to_string(),
            components: vec![nacelle],
        };
        assert!(matches!(
            assembly.validate(),
            Err(AircraftError::BadPlacement(name, _)) if name == "nacelle_left"
        ));

        // A nacelle with no position is valid: the field is optional so an old
        // assembly still parses and validates.
        let bare = AircraftComponent {
            name: "nacelle_left".to_string(),
            kind: ComponentKind::Nacelle,
            params: ComponentParams::Nacelle {
                length_m: 2.0,
                outer_radius_m: 0.6,
                inner_radius_m: 0.45,
                axial_stations: 6,
                radial_points: 24,
                position: None,
            },
            material: None,
        };
        let assembly = AircraftAssembly {
            name: "twin".to_string(),
            components: vec![bare],
        };
        assert!(assembly.validate().is_ok());
    }

    #[test]
    fn first_wing_and_first_engine_finders() {
        let assembly = trainer_assembly();
        assert_eq!(
            assembly.first_wing().map(|component| component.name.as_str()),
            Some("main_wing")
        );
        assert_eq!(
            assembly.first_engine().map(|component| component.name.as_str()),
            Some("engine_left")
        );

        let no_wing = AircraftAssembly {
            name: "trainer".to_string(),
            components: vec![fuselage_component("fuselage")],
        };
        assert!(no_wing.first_wing().is_none());
    }
}
