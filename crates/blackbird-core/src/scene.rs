//! Versioned scene JSON, canonical SHA-256 hashing, run receipts, and .jsonl journal.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::aircraft::AircraftAssembly;
use crate::atmosphere::AtmosphereCondition;
use crate::named_selection::{MaterialAssignment, NamedSelection};

pub const CURRENT_SCHEMA_VERSION: &str = "0.1.0";

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported future schema_version '{0}' (max supported '{CURRENT_SCHEMA_VERSION}')")]
    UnknownFutureVersion(String),
    #[error("missing schema_version field")]
    MissingSchemaVersion,
    #[error("{0}")]
    Validation(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AirfoilSource {
    Naca4 { code: String },
    UiucDat { path: String },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct WingConfig {
    pub span_m: f64,
    pub root_chord_m: f64,
    pub tip_chord_m: f64,
    pub n_span: usize,
    pub n_chord: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_height_m: Option<f64>,
    /// Leading-edge sweep, degrees. Positive is swept aft.
    ///
    /// The vortex lattice solves a station list, so a swept planform is a
    /// different induced-flow problem and produces a different lift slope. It
    /// used to be a display-only angle: the view could show a swept wing while
    /// `solve_vlm_wing` solved an unswept sheet. Zero is the unswept wing and is
    /// not written, so an older scene keeps its hash.
    #[serde(default, skip_serializing_if = "is_zero_angle")]
    pub sweep_deg: f64,
    /// Dihedral, degrees. Positive raises the tips.
    ///
    /// Display geometry and lattice geometry are the same number now: the tip
    /// sits at `z = (b/2)*tan(dihedral)` in both. Zero is not written.
    #[serde(default, skip_serializing_if = "is_zero_angle")]
    pub dihedral_deg: f64,
}

/// Serde helper: an absent-by-default angle is one a case did not state.
///
/// Written as a free function because `skip_serializing_if` needs a path, and
/// `f64::is_zero` does not exist. A zero angle is the unswept, flat wing, which
/// is what every scene written before these fields existed already solves.
fn is_zero_angle(v: &f64) -> bool {
    *v == 0.0
}

impl Default for WingConfig {
    fn default() -> Self {
        Self {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 24,
            n_chord: 4,
            ground_height_m: None,
            sweep_deg: 0.0,
            dihedral_deg: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct PropellerParams {
    pub radius_m: f64,
    pub hub_radius_m: f64,
    pub num_blades: usize,
    pub rpm: f64,
    pub pitch_deg_at_75pct: f64,
    pub chord_m: f64,
    pub freestream_m_s: f64,
    pub rho_kg_m3: f64,
    pub y_center_m: f64,
}

impl Default for PropellerParams {
    fn default() -> Self {
        Self {
            radius_m: 0.45,
            hub_radius_m: 0.08,
            num_blades: 2,
            rpm: 4_500.0,
            pitch_deg_at_75pct: 22.0,
            chord_m: 0.06,
            freestream_m_s: 25.0,
            rho_kg_m3: 1.225,
            y_center_m: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct UnsteadyParams {
    pub chord_m: f64,
    pub freestream_m_s: f64,
    pub mean_alpha_deg: f64,
    pub amp_alpha_deg: f64,
    pub reduced_freq_k: f64,
    pub static_stall_deg: f64,
    pub steps_per_cycle: usize,
    pub cycles: usize,
    pub enable_gust: bool,
    /// Altitude above ground at which the gust is sampled, metres.
    ///
    /// The Dryden scale length is `Lw = h`, so this number *is* the gust a case
    /// flies: the solver used to type `60.0` into its own filter for every
    /// scene, which made a 10 m flight and a 300 m flight the same turbulence.
    /// Required when `enable_gust` is true; preflight refuses a gust case that
    /// does not say. Not written when absent, so an unsteady scene from before
    /// this field keeps its hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub altitude_m: Option<f64>,
    /// Mean wind at 20 ft (6.096 m), m/s. The Dryden RMS vertical gust is 0.1
    /// times this. Required when `enable_gust` is true, for the same reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind_20ft_m_s: Option<f64>,
}

impl Default for UnsteadyParams {
    fn default() -> Self {
        Self {
            chord_m: 1.0,
            freestream_m_s: 30.0,
            mean_alpha_deg: 10.0,
            amp_alpha_deg: 10.0,
            reduced_freq_k: 0.10,
            static_stall_deg: 13.5,
            steps_per_cycle: 180,
            cycles: 2,
            enable_gust: true,
            // `Default` is a demo schedule, not a case: the scene path requires
            // these two from the scene so a demo cannot become a physics input.
            altitude_m: None,
            wind_20ft_m_s: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RansModelChoice {
    SpalartAllmaras,
    #[default]
    KOmegaSst,
}

/// What the RANS solver integrates forces on.
///
/// The structured block-channel case returns drag only. An airfoil goes to the
/// unstructured finite-volume solver, which integrates pressure and wall shear
/// over the body and reports lift and pitching moment as well. Absent in an
/// older scene, which is the channel case.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RansGeometry {
    #[default]
    Step,
    Airfoil,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RansParams {
    #[serde(default)]
    pub geometry: RansGeometry,
    /// First-cell height for the airfoil grid, metres. The wall function needs a
    /// first cell outside the viscous sublayer; the solver reports the y+ it
    /// measured, so this is an input, not a promise.
    #[serde(default = "default_rans_first_height_m")]
    pub first_height_m: f64,
    #[serde(default)]
    pub model: RansModelChoice,
    pub reynolds: f64,
    pub freestream_u: f64,
    pub iterations: usize,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
}

impl Default for RansParams {
    fn default() -> Self {
        Self {
            geometry: RansGeometry::Step,
            first_height_m: default_rans_first_height_m(),
            model: RansModelChoice::KOmegaSst,
            reynolds: 3_000_000.0,
            freestream_u: 1.0,
            iterations: 60,
            nx: 24,
            ny: 12,
            nz: 6,
        }
    }
}

fn default_rans_first_height_m() -> f64 {
    5.0e-4
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct LbmParams {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub steps: u32,
    pub omega: f32,
    pub body_fx: f32,
}

impl Default for LbmParams {
    fn default() -> Self {
        // CPU Poiseuille defaults.
        Self {
            nx: 8,
            ny: 21,
            nz: 4,
            steps: 1_500,
            omega: 1.0,
            body_fx: 1e-5,
        }
    }
}

impl LbmParams {
    pub fn gpu_default() -> Self {
        Self {
            nx: 128,
            ny: 128,
            nz: 128,
            steps: 40,
            omega: 1.2,
            body_fx: 0.0,
        }
    }
}

fn default_cpu_lbm() -> LbmParams {
    LbmParams::default()
}

fn default_gpu_lbm() -> LbmParams {
    LbmParams::gpu_default()
}

/// Solver selected by a scene. `panel_2d` is the default for old scenes
/// and is not serialized, so old scene hashes do not change.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SolverChoice {
    #[default]
    Panel2d,
    Vlm {
        #[serde(default)]
        wing: WingConfig,
    },
    Propwash {
        #[serde(default)]
        wing: WingConfig,
        #[serde(default)]
        propeller: PropellerParams,
    },
    Unsteady {
        #[serde(default)]
        unsteady: UnsteadyParams,
    },
    Rans {
        #[serde(default)]
        rans: RansParams,
    },
    LbmPoiseuilleCpu {
        #[serde(default = "default_cpu_lbm")]
        lbm: LbmParams,
    },
    GpuLbmBench {
        #[serde(default = "default_gpu_lbm")]
        lbm: LbmParams,
    },
}

impl SolverChoice {
    pub fn is_panel_2d(&self) -> bool {
        matches!(self, SolverChoice::Panel2d)
    }

    /// Whether this scene solves a 3D wing with the vortex lattice method.
    ///
    /// `vlm` and `propwash` both hand `operating_point.mach` to
    /// `vlm::solve_vlm_wing`, which shares one Prandtl-Glauert limit, so
    /// pre-flight treats them together.
    pub fn is_vlm_wing(&self) -> bool {
        matches!(self, SolverChoice::Vlm { .. } | SolverChoice::Propwash { .. })
    }

    /// Whether the demo may auto-select this solver. `gpu_lbm_bench` is a
    /// benchmark, not a case type, so the demo never auto-selects it.
    pub fn is_demo_eligible(&self) -> bool {
        !matches!(self, SolverChoice::GpuLbmBench { .. })
    }

    /// Names of the demo-eligible solvers, in enum order, via `name()`.
    pub fn demo_eligible_solver_names() -> Vec<&'static str> {
        [
            SolverChoice::Panel2d,
            SolverChoice::Vlm {
                wing: Default::default(),
            },
            SolverChoice::Propwash {
                wing: Default::default(),
                propeller: Default::default(),
            },
            SolverChoice::Unsteady {
                unsteady: Default::default(),
            },
            SolverChoice::Rans {
                rans: Default::default(),
            },
            SolverChoice::LbmPoiseuilleCpu {
                lbm: Default::default(),
            },
            SolverChoice::GpuLbmBench {
                lbm: Default::default(),
            },
        ]
        .iter()
        .filter(|s| s.is_demo_eligible())
        .map(|s| s.name())
        .collect()
    }

    pub fn name(&self) -> &'static str {
        match self {
            SolverChoice::Panel2d => "panel_2d",
            SolverChoice::Vlm { .. } => "vlm",
            SolverChoice::Propwash { .. } => "propwash",
            SolverChoice::Unsteady { .. } => "unsteady",
            SolverChoice::Rans { .. } => "rans",
            SolverChoice::LbmPoiseuilleCpu { .. } => "lbm_poiseuille_cpu",
            SolverChoice::GpuLbmBench { .. } => "gpu_lbm_bench",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OperatingPoint {
    pub angle_of_attack_deg: f64,
    pub reynolds_number: f64,
    #[serde(default)]
    pub mach: f64,
    #[serde(default = "default_ncrit")]
    pub n_crit: f64,
}

fn default_ncrit() -> f64 {
    9.0
}

/// Size field for Gmsh meshing. Only `uniform` exists in this slice.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeshSizeField {
    Uniform {
        h_max: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        h_min: Option<f64>,
    },
}

/// One named Gmsh physical group declared in the scene.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeshPhysicalGroup {
    pub name: String,
    pub dimension: u8,
}

/// Mesh contract spec for a scene (F11). Optional; absent in old scenes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeshSpec {
    pub size_field: MeshSizeField,
    #[serde(default)]
    pub physical_groups: Vec<MeshPhysicalGroup>,
}

/// Terrain shape a case is solved and displayed against.
///
/// This is the scene-side description only: `blackbird-core::ground` owns the
/// heights and the contact laws, and the UI owns the display mesh. Keeping the
/// spec here means a case carries the ground it was measured on, instead of the
/// viewer guessing a flat quad.
///
/// Only a `uniform` grid shape exists. A height field has a number of samples
/// and a domain; there is nothing to choose. `hill_amplitude_m = 0` is a valid
/// level ground, so a case can say "flat" explicitly rather than by omission.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct TerrainSpec {
    /// Square domain extent [m], centred on the origin.
    pub extent_m: f64,
    /// Height samples along x and y. Both are real solver resolution: a coarse
    /// grid makes a hill into a ramp.
    pub nx: usize,
    pub ny: usize,
    #[serde(default)]
    pub hill_amplitude_m: f64,
    #[serde(default = "default_terrain_wavelength_m")]
    pub hill_wavelength_m: f64,
    #[serde(default)]
    pub seed: u64,
}

fn default_terrain_wavelength_m() -> f64 {
    40.0
}

impl Default for TerrainSpec {
    fn default() -> Self {
        Self {
            extent_m: 200.0,
            nx: 48,
            ny: 48,
            hill_amplitude_m: 0.0,
            hill_wavelength_m: default_terrain_wavelength_m(),
            seed: 0,
        }
    }
}

impl TerrainSpec {
    /// Build the `blackbird_core::ground::Terrain` this spec describes.
    ///
    /// A bad spec is refused by `Terrain::analytic`, which names the field. This
    /// is deliberately not a second validator: one authority for what a terrain
    /// may be.
    pub fn to_terrain(&self) -> Result<crate::ground::Terrain, crate::ground::TerrainError> {
        crate::ground::Terrain::analytic(
            self.extent_m,
            self.nx,
            self.ny,
            self.hill_amplitude_m,
            self.hill_wavelength_m,
            self.seed,
        )
    }
}

/// Sun and sky for the viewport, as the scene states it.
///
/// Optional and not written when absent, so an old scene keeps its hash and the
/// viewport keeps its built-in light. When the place and time are present the
/// sun direction comes from [`crate::solar`], so the light in a picture is the
/// light at that place and hour rather than a hand-set angle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightingSpec {
    /// Where and when. Absent keeps the manual angles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun: Option<crate::solar::SolarTime>,
    /// Manual override, degrees clockwise from +X. Used only when `sun` is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_azimuth_deg: Option<f64>,
    /// Manual override, degrees above the horizon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_elevation_deg: Option<f64>,
    /// Cloud cover, 0 (clear) to 1 (overcast).
    #[serde(default)]
    pub cloud_cover: f64,
    /// Advection speed of the cloud pattern, m/s.
    #[serde(default)]
    pub cloud_advection_m_s: f64,
    /// Full wavelength of the cloud pattern, metres.
    #[serde(default)]
    pub cloud_wavelength_m: f64,
    /// Scene time, seconds.
    #[serde(default)]
    pub time_s: f64,
}

impl LightingSpec {
    /// Rejects numbers the viewport cannot draw instead of clamping them.
    pub fn validate(&self) -> Result<(), SceneError> {
        if self.cloud_cover.is_finite() && !(0.0..=1.0).contains(&self.cloud_cover) {
            return Err(SceneError::Validation(format!(
                "lighting.cloud_cover {} is outside 0..=1",
                self.cloud_cover
            )));
        }
        for (name, v) in [
            ("cloud_advection_m_s", self.cloud_advection_m_s),
            ("cloud_wavelength_m", self.cloud_wavelength_m),
            ("time_s", self.time_s),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(SceneError::Validation(format!(
                    "lighting.{name} {v} is not a non-negative number"
                )));
            }
        }
        if self.cloud_cover > 0.0 && self.cloud_wavelength_m <= 0.0 {
            return Err(SceneError::Validation(
                "lighting.cloud_wavelength_m must be > 0 when cloud_cover > 0".to_string(),
            ));
        }
        if let Some(sun) = self.sun {
            sun.validate()
                .and_then(|_| sun.position().map(|_| ()))
                .map_err(|e| SceneError::Validation(format!("lighting.sun: {e}")))?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaseScene {
    pub schema_version: String,
    pub case_name: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub airfoil: Option<AirfoilSource>,
    pub operating_point: OperatingPoint,
    #[serde(default)]
    pub atmosphere: AtmosphereCondition,
    #[serde(default, skip_serializing_if = "SolverChoice::is_panel_2d")]
    pub solver: SolverChoice,
    /// Named parametric aircraft assembly (F10). Optional and not
    /// written when absent, so old scenes parse unchanged and keep
    /// their hash. When present and the solver is vlm/propwash, the
    /// assembly wing (and propeller engine) win over the inline
    /// solver config; see `blackbird-solvers::aircraft`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aircraft: Option<AircraftAssembly>,
    /// Mesh contract spec (F11). Optional and not written when absent,
    /// so old scenes parse unchanged and keep their hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshSpec>,
    /// Ground the case is measured against. Optional and not written when
    /// absent, so old scenes parse unchanged and keep their hash. When present,
    /// the viewer builds its ground surface from these heights instead of a
    /// single flat quad, and a contact case uses the same terrain the display
    /// shows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<TerrainSpec>,
    /// Sun, sky and cloud for the viewport. Optional and not written when
    /// absent, so an old scene parses unchanged and keeps its hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lighting: Option<LightingSpec>,
    /// Named selections (F12). Optional in the JSON sense: absent or
    /// empty in old scenes, so old scenes parse unchanged and keep
    /// their hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub named_selections: Vec<NamedSelection>,
    /// Material assignments by named selection (F12). Same rule.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub material_assignments: Vec<MaterialAssignment>,
}

impl CaseScene {
    /// Parses a scene JSON string, migrating known older versions and rejecting unknown future ones.
    pub fn from_json_str(raw: &str) -> Result<Self, SceneError> {
        let mut val: serde_json::Value = serde_json::from_str(raw)?;
        let version = val
            .get("schema_version")
            .and_then(|v| v.as_str())
            .ok_or(SceneError::MissingSchemaVersion)?
            .to_string();

        match version.as_str() {
            "0.1.0" => {}
            "0.0.1" => {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "schema_version".to_string(),
                        serde_json::Value::String(CURRENT_SCHEMA_VERSION.to_string()),
                    );
                }
            }
            other => return Err(SceneError::UnknownFutureVersion(other.to_string())),
        }

        Ok(serde_json::from_value(val)?)
    }

    /// Bundled "First flight" template scene for a NACA 0012 airfoil.
    pub fn first_flight_naca0012_json() -> &'static str {
        include_str!("../templates/first_flight_naca0012.json")
    }

    /// Parsed bundled "First flight" template scene for a NACA 0012 airfoil.
    pub fn first_flight_naca0012_scene() -> Result<Self, SceneError> {
        CaseScene::from_json_str(Self::first_flight_naca0012_json())
    }

    /// Canonical SHA-256 hex digest of the serialized scene.
    pub fn canonical_hash(&self) -> Result<String, SceneError> {
        let bytes = serde_json::to_vec(self)?;
        Ok(sha256_hex(&bytes))
    }
}

/// Computes lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest.as_slice() {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadlineCoefficients {
    pub cl: f64,
    pub cd: f64,
    pub cm: f64,
    pub attached_flow: bool,
}

fn default_solver_name() -> String {
    "panel_2d".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReceipt {
    pub run_id: String,
    pub scene_hash: String,
    #[serde(default = "default_solver_name")]
    pub solver: String,
    pub solver_version: String,
    pub seed: u64,
    /// The adapter that ran the solve, or the CPU path and which queue ran it.
    ///
    /// A queue adapter that cannot probe `wgpu` must say so rather than
    /// overwriting the name with a constant that reads like an adapter name:
    /// `"cpu: daemon queue"` is a CPU path, and `"cpu"` from `run_scene` means
    /// the same thing. Only `blackbird run` names a real adapter, because it is
    /// the only place that probes one.
    pub host_gpu: String,
    pub status: String,
    pub results_hash: String,
    pub headline_coefficients: HeadlineCoefficients,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalEntry {
    pub actor: String,
    pub operation: String,
    pub parameters: serde_json::Value,
    pub resulting_scene_hash: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Item 9 wiring: a scene can state its sun, and the block is optional so
    /// an older scene keeps its hash and the built-in light.
    #[test]
    fn a_scene_can_state_its_sun_and_cloud() {
        let with_light = r#"{"schema_version":"0.1.0","case_name":"sun","airfoil":{"kind":"naca4","code":"0012"},
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},
            "lighting":{"sun":{"latitude_deg":51.5,"longitude_deg":-0.13,"year":2026,"month":6,"day":21,"hour_utc":8.0},
            "cloud_cover":0.7,"cloud_advection_m_s":10.0,"cloud_wavelength_m":40.0,"time_s":3.0}}"#;
        let s = CaseScene::from_json_str(with_light).unwrap();
        let spec = s.lighting.expect("lighting parsed");
        spec.validate().expect("a real place and hour");
        let pos = spec.sun.unwrap().position().unwrap();
        println!(
            "lighting: sun elevation {:.3} deg, azimuth {:.3} deg (London, 2026-06-21 08:00 UTC)",
            pos.elevation_deg, pos.azimuth_deg
        );
        assert!(pos.elevation_deg > 0.0, "the sun is up in June at 08:00");

        // A scene without the block keeps the built-in light and its old hash.
        let plain = r#"{"schema_version":"0.1.0","case_name":"sun","airfoil":{"kind":"naca4","code":"0012"},
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#;
        let p = CaseScene::from_json_str(plain).unwrap();
        assert!(p.lighting.is_none());
        assert!(!serde_json::to_string(&p).unwrap().contains("\"lighting\""));

        // Numbers the viewport cannot draw are refused, not clamped.
        for bad in [
            r#"{"cloud_cover":1.4}"#,
            r#"{"cloud_cover":0.5,"cloud_wavelength_m":0.0}"#,
            r#"{"time_s":-1.0}"#,
            r#"{"sun":{"latitude_deg":120.0,"longitude_deg":0.0,"year":2026,"month":6,"day":21,"hour_utc":8.0}}"#,
        ] {
            let spec: LightingSpec = serde_json::from_str(bad).unwrap();
            let err = spec.validate().expect_err("must refuse").to_string();
            println!("lighting refused {bad} -> {err}");
        }
    }

    #[test]
    fn old_scene_defaults_to_panel_and_hash_is_stable() {
        let old = r#"{"schema_version":"0.1.0","case_name":"naca0012","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        let s = CaseScene::from_json_str(old).unwrap();
        assert_eq!(s.solver, SolverChoice::Panel2d);
        assert!(s.airfoil.is_some());
        // Serialized form must not gain a solver field.
        let out = serde_json::to_string(&s).unwrap();
        assert!(!out.contains("\"solver\""), "default panel_2d must not serialize: {out}");
        // Hash equals hashing the same struct built the old way.
        let expected = sha256_hex(serde_json::to_vec(&s).unwrap().as_slice());
        assert_eq!(s.canonical_hash().unwrap(), expected);
    }

    #[test]
    fn first_flight_hash_unchanged_by_aircraft_field() {
        // The optional `aircraft` field must not change old hashes:
        // this is the hash of the bundled first-flight template measured
        // on main before the field existed (F10).
        let s = CaseScene::first_flight_naca0012_scene().unwrap();
        assert!(s.aircraft.is_none());
        assert!(!serde_json::to_string(&s).unwrap().contains("\"aircraft\""));
        assert_eq!(
            s.canonical_hash().unwrap(),
            "b991714ad7ea561a9ae3b39279afb8a2fa3fd99c4b66b493c336460da1576c88"
        );
    }

    #[test]
    fn scene_with_trainer_aircraft_parses() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"trainer","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]}}"#;
        let s = CaseScene::from_json_str(raw).unwrap();
        let aircraft = s.aircraft.as_ref().expect("aircraft present");
        assert_eq!(aircraft.name, "trainer");
        assert_eq!(aircraft.components.len(), 1);
        assert!(serde_json::to_string(&s).unwrap().contains("\"aircraft\""));
    }

    #[test]
    fn vlm_scene_round_trips_without_airfoil() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"wing","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":0.8,"n_span":24,"n_chord":4}}}"#;
        let s = CaseScene::from_json_str(raw).unwrap();
        assert!(s.airfoil.is_none());
        match &s.solver {
            SolverChoice::Vlm { wing } => assert!((wing.tip_chord_m - 0.8).abs() < 1e-12),
            other => panic!("expected vlm, got {other:?}"),
        }
        let out = serde_json::to_string(&s).unwrap();
        assert!(out.contains("\"solver\""));
        let s2 = CaseScene::from_json_str(&out).unwrap();
        assert_eq!(s.canonical_hash().unwrap(), s2.canonical_hash().unwrap());
    }

    #[test]
    fn old_receipt_without_solver_field_parses() {
        let raw = r#"{"run_id":"run-x","scene_hash":"abc","solver_version":"0.1.0","seed":0,"host_gpu":"cpu","status":"completed","results_hash":"def","headline_coefficients":{"cl":0.1,"cd":0.01,"cm":0.0,"attached_flow":true}}"#;
        let r: RunReceipt = serde_json::from_str(raw).unwrap();
        assert_eq!(r.solver, "panel_2d");
    }

    #[test]
    fn scene_rejects_future_version_and_hashes_deterministically() {
        let future = r#"{"schema_version":"9.9.9","case_name":"x","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        assert!(matches!(
            CaseScene::from_json_str(future),
            Err(SceneError::UnknownFutureVersion(_))
        ));

        let valid = r#"{"schema_version":"0.1.0","case_name":"naca0012","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        let s1 = CaseScene::from_json_str(valid).unwrap();
        let s2 = CaseScene::from_json_str(valid).unwrap();
        assert_eq!(s1.canonical_hash().unwrap(), s2.canonical_hash().unwrap());
    }

    #[test]
    fn solver_choice_demo_eligibility() {
        assert!(SolverChoice::Panel2d.is_demo_eligible());
        assert!(SolverChoice::Vlm {
            wing: Default::default()
        }
        .is_demo_eligible());
        assert!(SolverChoice::Propwash {
            wing: Default::default(),
            propeller: Default::default()
        }
        .is_demo_eligible());
        assert!(SolverChoice::Unsteady {
            unsteady: Default::default()
        }
        .is_demo_eligible());
        assert!(SolverChoice::Rans {
            rans: Default::default()
        }
        .is_demo_eligible());
        assert!(SolverChoice::LbmPoiseuilleCpu {
            lbm: Default::default()
        }
        .is_demo_eligible());
        assert!(!SolverChoice::GpuLbmBench {
            lbm: Default::default()
        }
        .is_demo_eligible());
        assert_eq!(
            SolverChoice::demo_eligible_solver_names(),
            vec!["panel_2d", "vlm", "propwash", "unsteady", "rans", "lbm_poiseuille_cpu"]
        );
    }

    #[test]
    fn scene_mesh_spec_parses_and_round_trips() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"mesh_box","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000000.0},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]}}"#;
        let s = CaseScene::from_json_str(raw).unwrap();
        let mesh = s.mesh.as_ref().expect("mesh present");
        match &mesh.size_field {
            MeshSizeField::Uniform { h_max, h_min } => {
                assert_eq!(*h_max, 0.5);
                assert!(h_min.is_none());
            }
        }
        assert_eq!(mesh.physical_groups.len(), 1);
        assert_eq!(mesh.physical_groups[0].name, "solid");
        assert_eq!(mesh.physical_groups[0].dimension, 3);
        let out = serde_json::to_string(&s).unwrap();
        let s2 = CaseScene::from_json_str(&out).unwrap();
        assert_eq!(s.canonical_hash().unwrap(), s2.canonical_hash().unwrap());
    }

    #[test]
    fn scene_without_mesh_still_parses_and_hashes_stable() {
        let old = r#"{"schema_version":"0.1.0","case_name":"naca0012","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        let s = CaseScene::from_json_str(old).unwrap();
        assert!(s.mesh.is_none());
        let out = serde_json::to_string(&s).unwrap();
        assert!(!out.contains("\"mesh\""), "absent mesh must not serialize: {out}");
    }

    #[test]
    fn scene_named_selections_round_trip_and_hash_stable() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"trainer","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"vlm"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]},"mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},"named_selections":[{"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}},{"name":"solid_sel","target":{"kind":"physical_group","group":"solid"}}],"material_assignments":[{"selection":"wing_sel","material":"Ti-6Al-4V"}]}"#;
        let s = CaseScene::from_json_str(raw).unwrap();
        assert_eq!(s.named_selections.len(), 2);
        assert_eq!(s.material_assignments.len(), 1);
        let out = serde_json::to_string(&s).unwrap();
        let s2 = CaseScene::from_json_str(&out).unwrap();
        assert_eq!(s, s2);
        assert_eq!(s.canonical_hash().unwrap(), s2.canonical_hash().unwrap());
    }

    /// The `terrain` field is additive: an old scene carries no ground, parses
    /// unchanged, serializes without the key and hashes the same. A new scene
    /// with hills round-trips and its hash changes, which is what makes the
    /// ground part of the case identity rather than a viewer setting.
    #[test]
    fn scene_terrain_is_optional_and_changes_the_hash_only_when_present() {
        let old = r#"{"schema_version":"0.1.0","case_name":"flat","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        let flat = CaseScene::from_json_str(old).unwrap();
        assert!(flat.terrain.is_none(), "an old scene has no ground spec");
        let out = serde_json::to_string(&flat).unwrap();
        assert!(
            !out.contains("terrain"),
            "absent terrain must not serialize: {out}"
        );

        let hilly = r#"{"schema_version":"0.1.0","case_name":"flat","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0},"terrain":{"extent_m":200.0,"nx":24,"ny":24,"hill_amplitude_m":4.0,"hill_wavelength_m":60.0,"seed":3}}"#;
        let hills = CaseScene::from_json_str(hilly).unwrap();
        let spec = hills.terrain.expect("the ground spec must parse");
        assert_eq!(spec.nx, 24);
        assert_eq!(spec.hill_amplitude_m, 4.0);

        // The spec builds the physics terrain it describes.
        let terrain = spec.to_terrain().expect("a valid ground spec");
        assert_eq!(terrain.nx, 24);
        assert_eq!(terrain.heights.len(), 24 * 24);
        assert!(
            terrain.heights.iter().any(|h| h.abs() > 0.5),
            "a 4 m hill field must have real relief"
        );

        // Round-trip keeps the spec and the hash.
        let back = serde_json::to_string(&hills).unwrap();
        let again = CaseScene::from_json_str(&back).unwrap();
        assert_eq!(hills.canonical_hash().unwrap(), again.canonical_hash().unwrap());

        // The ground is part of the case identity: same airfoil, different
        // terrain, different hash.
        assert_ne!(
            flat.canonical_hash().unwrap(),
            hills.canonical_hash().unwrap(),
            "two cases with different ground must not share a hash"
        );
    }

    /// The gust's flight condition is part of the case only when stated.
    ///
    /// `UnsteadyParams` gained `altitude_m` and `wind_20ft_m_s` because the
    /// solver had been typing `60.0` m and `4.0` m/s into its Dryden filter for
    /// every scene. An unsteady scene written before the fields existed must
    /// parse, serialize without them and keep its hash; a scene that states them
    /// keeps them through the round trip.
    #[test]
    fn unsteady_gust_weather_is_optional_and_changes_the_hash_only_when_present() {
        let old = r#"{"schema_version":"0.1.0","case_name":"u","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":10.0,"reynolds_number":1000000.0},"solver":{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":true}}}"#;
        let bare = CaseScene::from_json_str(old).expect("an old unsteady scene parses");
        let SolverChoice::Unsteady { unsteady } = &bare.solver else {
            panic!("expected the unsteady solver");
        };
        assert!(unsteady.altitude_m.is_none());
        assert!(unsteady.wind_20ft_m_s.is_none());
        let out = serde_json::to_string(&bare).unwrap();
        // `geometric_altitude_m` lives in the atmosphere block, so the keys are
        // matched as JSON keys, not as substrings.
        assert!(
            !out.contains("\"altitude_m\":") && !out.contains("\"wind_20ft_m_s\":"),
            "absent weather must not serialize, or every old hash changes: {out}"
        );

        let stated = old.replace(
            r#""enable_gust":true"#,
            r#""enable_gust":true,"altitude_m":120.0,"wind_20ft_m_s":7.0"#,
        );
        let with_weather = CaseScene::from_json_str(&stated).expect("stated weather parses");
        let SolverChoice::Unsteady { unsteady } = &with_weather.solver else {
            panic!("expected the unsteady solver");
        };
        assert_eq!(unsteady.altitude_m, Some(120.0));
        assert_eq!(unsteady.wind_20ft_m_s, Some(7.0));
        assert_ne!(
            bare.canonical_hash().unwrap(),
            with_weather.canonical_hash().unwrap(),
            "a different flight condition is a different case"
        );
        // Round trip keeps both numbers.
        let back = serde_json::to_string(&with_weather).unwrap();
        let again = CaseScene::from_json_str(&back).unwrap();
        assert_eq!(
            with_weather.canonical_hash().unwrap(),
            again.canonical_hash().unwrap()
        );
    }

    /// A terrain spec the physics model refuses must be refused by name, not
    /// silently corrected into something plausible.
    #[test]
    fn a_bad_terrain_spec_is_refused_by_name() {
        let raw = r#"{"schema_version":"0.1.0","case_name":"bad","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0},"terrain":{"extent_m":-5.0,"nx":1,"ny":1,"hill_amplitude_m":0.0}}"#;
        let s = CaseScene::from_json_str(raw).unwrap();
        let spec = s.terrain.expect("the spec parses; it is the physics that refuses it");
        let err = spec.to_terrain().expect_err("a 1x1 grid over a negative extent is not a terrain");
        let msg = err.to_string();
        assert!(
            msg.contains("extent") || msg.contains("nx") || msg.contains("grid"),
            "the refusal must name the field: {msg}"
        );
    }

    #[test]
    fn scene_without_named_selections_does_not_serialize_them() {
        let old = r#"{"schema_version":"0.1.0","case_name":"naca0012","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#;
        let s = CaseScene::from_json_str(old).unwrap();
        assert!(s.named_selections.is_empty());
        assert!(s.material_assignments.is_empty());
        let out = serde_json::to_string(&s).unwrap();
        assert!(
            !out.contains("named_selections"),
            "absent selections must not serialize: {out}"
        );
        assert!(
            !out.contains("material_assignments"),
            "absent assignments must not serialize: {out}"
        );
    }
}
