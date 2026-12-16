//! Versioned scene JSON, canonical SHA-256 hashing, run receipts, and .jsonl journal.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use blackbird_ext_abi::AppliedExtension;

use crate::aircraft::AircraftAssembly;
use crate::atmosphere::AtmosphereCondition;
use crate::named_selection::{MaterialAssignment, NamedSelection};

pub const CURRENT_SCHEMA_VERSION: &str = "0.1.0";

/// Resource budget for one rigid scene run (adversarial cycle 4): the
/// XPBD loop is brute-force all-pairs, so bodies and steps are capped
/// by name instead of letting a scene file ask for 2^32 substeps or a
/// pair count no host can finish. 1e6 substeps is ~4.6 h at 60 Hz;
/// 1024 bodies is ~524k pairs per substep.
pub const MAX_RIGID_STEPS: u32 = 1_000_000;
pub const MAX_RIGID_BODIES: usize = 1024;
/// Largest rigid substep [s] a scene may state. `dt_s` is a fixed
/// XPBD substep, not a frame time: past 1 s a body under Earth
/// gravity moves ~4.9 m per substep and tunnels through the contact
/// geometry the position solve can see, so the result is a teleport,
/// not a simulation. Use more steps of a smaller dt.
pub const MAX_RIGID_DT_S: f64 = 1.0;
/// Smallest rigid substep [s] a scene may state (adversarial cycle
/// 6): below 1 ns the XPBD arithmetic itself breaks — `dt²`
/// underflows toward zero, so `α̃ = α/dt²` and the reported joint
/// force `|λ|/dt²` overflow to infinity (serialized as JSON null)
/// and the joint solve silently does nothing. 1 ns is already a
/// 1 GHz substep no gated scene approaches (the finest gate uses
/// 1/240 s); use a larger dt.
pub const MIN_RIGID_DT_S: f64 = 1.0e-9;
/// Joint budget for one rigid scene (step R6): each joint is solved
/// every position iteration of every substep, so the count is capped
/// by name like bodies and steps. 8192 joints at the 1024-body cap
/// is already a dense constraint graph no gated scene approaches.
pub const MAX_RIGID_JOINTS: usize = 8192;
/// Static-collider budgets for one rigid scene (step R8): a
/// heightfield's sample count, a mesh's triangle/vertex counts,
/// and the number of static meshes. Each sizes solver arrays
/// directly from the scene file, so each is capped by name like
/// bodies and joints.
pub const MAX_RIGID_TERRAIN_SAMPLES: usize = 1_000_000;
pub const MAX_RIGID_MESH_TRIANGLES: usize = 262_144;
pub const MAX_RIGID_MESH_VERTICES: usize = 1_000_000;
pub const MAX_RIGID_STATIC_MESHES: usize = 64;
/// Work budget for one rigid scene run (adversarial cycle 6): the
/// per-field caps alone admit 8192 joints × 1e6 substeps (or 1024
/// bodies × 1e6), which is billions of constraint solves in a run
/// path with no mid-solve cancellation — effectively forever, with
/// the daemon worker leaked. `(bodies + joints) × steps` is capped
/// instead; 5e7 is far above every shipped/verify scene (<= ~10
/// bodies+joints × <= 600 steps) and still admits e.g. 100
/// bodies+joints for the full 1e6 substeps.
pub const MAX_RIGID_WORK_STEPS: u64 = 50_000_000;
/// Largest joint length a scene may state [m] — anchor components,
/// rest length, length limits (adversarial cycle 6). Anchors are
/// body-local points; at 1e308 m the anchor mass matrix overflows,
/// the XPBD correction goes NaN, and the joint silently does
/// nothing while reporting force 0. 1e6 m matches the wing
/// dimension cap and is already 1000 km from the body origin.
pub const MAX_RIGID_JOINT_LENGTH_M: f64 = 1.0e6;
/// Largest joint compliance a scene may state (adversarial cycle
/// 6), for `compliance_m_per_n`, `angular_compliance_rad_per_nm`,
/// and `drive_compliance_rad_per_nm` alike. At 1e308 the XPBD
/// `α̃ = α/dt²` is infinite, the correction is NaN, and the joint
/// silently does nothing. 1e6 m/N (1 N stretches the joint
/// 1000 km) is already softer than any constraint at scene scale;
/// a joint that should not constrain should be omitted.
pub const MAX_RIGID_JOINT_COMPLIANCE: f64 = 1.0e6;
/// Dynamic-body mass range a scene may state [kg] (adversarial
/// cycle 6): at 1e-308 kg inverse mass is infinite and the body
/// reaches a NaN state mid-run; at 1e308 kg total energy overflows
/// and the run refuses after validating clean. 1e-9 kg (a
/// microgram) to 1e12 kg (a mountain) is already far outside any
/// aircraft-scale scene. Static bodies are exempt above zero: they
/// are never integrated.
pub const MIN_RIGID_BODY_MASS_KG: f64 = 1.0e-9;
pub const MAX_RIGID_BODY_MASS_KG: f64 = 1.0e12;
/// Largest rigid shape dimension / velocity / gravity component a
/// scene may state (adversarial cycle 6): a 1e308 m radius has no
/// finite inertia and a 1e-308 m radius underflows it to zero —
/// both validated clean and refused at run — and 1e308 m/s or
/// m/s² overflow energy/state the same way. 1e6 matches the wing
/// and joint length caps; shape dimensions also need a floor so
/// inertia `m·r²` cannot underflow to zero at the mass floor.
pub const MAX_RIGID_DIMENSION_M: f64 = 1.0e6;
pub const MIN_RIGID_DIMENSION_M: f64 = 1.0e-9;
pub const MAX_RIGID_VELOCITY_M_S: f64 = 1.0e6;
pub const MAX_RIGID_GRAVITY_M_S2: f64 = 1.0e6;
/// Largest world-coordinate magnitude a rigid scene may state
/// [m] -- body `position_m`, terrain origin/heights, static-mesh
/// vertices (adversarial cycle 7). Position was the one uncapped
/// rigid input: a crate at x = 1e308 m validated clean and
/// "rested" at z = -0.085 m it never had (f64 spacing at that
/// magnitude swamps every contact offset, so the solve is
/// rounding noise with a success label), a terrain height of
/// 1e308 validated clean and refused at run on non-finite
/// energy, and a mesh vertex at 1e308 NaN'd the state with a
/// misleading dt/velocity message. 1e6 m (1000 km) matches the
/// wing/joint/dimension caps and is far past any aircraft-scale
/// scene. This is an *input* cap: a body may legitimately travel
/// past it during a run, and the finite-state/energy guards
/// remain the backstop there.
pub const MAX_RIGID_POSITION_M: f64 = 1.0e6;
/// Dense VLM panel budget: the lattice solve is dense in the panel
/// count, so an unbounded `n_span` (or aircraft `span_stations`)
/// allocated terabytes and aborted the process (adversarial cycle 4,
/// span_stations=100000). 8192 panels is already a 8192x8192 dense
/// system; the shipped cases use <= 96.
pub const MAX_VLM_PANELS: usize = 8192;
/// Dynamic-body mass ratio at or past which rigid contact
/// motion is named unproven (adversarial cycle 5, contact-solve
/// fixes cycles 6-7). The old per-manifold Gauss-Seidel solve
/// held equal 1 m boxes at 60 Hz only to ~50:1 (65 mm sink),
/// crushed the light box through the ground at 70:1 and ejected
/// it metres at 10^4:1; the coupled contact solve now holds
/// that aligned stack at rest for 600 steps to 10^7:1 (the
/// cycle-6 several-hundred-step ejection was the positional
/// stick cancelling the position-normal correction's own
/// tangential anchor motion, fixed in cycle 7). Face clipping
/// plus the positional stick cone/beta fix (cycle 8) also
/// hold yawed (5 degrees, to 1000:1) and pitched-heavy
/// (1 degree, every measured ratio 10:1..1000:1) equal-box
/// stacks at rest for 600 steps, and the iterative coupled
/// solve (cycle 8, support subset widened to the friction
/// angle and tangential systems coupled iteratively on the
/// final pass in cycle 9) holds single islands on a selected
/// support subset (cycle 10: island size no longer gates the
/// iterative solve; subsets past 256 points are decimated to
/// four spread points per support manifold and then
/// load-selected, labelled with counts; towers to 64 boxes
/// and a 27-box pile rest, a 64-box mixed-mass pile rests
/// under partial selection, a heavy-over-light layered
/// 64-box pile degrades to ~0.05 m displacement at 100:1
/// instead of collapsing). The coupled-friction
/// diagonal regularisation (cycle 9, same capped form as the
/// per-manifold friction solve) also holds the 1-degree
/// pitched-light stack (5:1..100:1), yaw+pitch heavy/light
/// stacks, and unequal-size yaw/pitch stacks at rest for
/// 600 steps. Alternating-yaw towers rest at 8/9/16/24/32
/// boxes and, with cycle-10 subset selection, at 33/48 boxes
/// past the 256-point support bound (degrading at 64). The
/// 16-box tower's step-505 narrowphase hang (EPA face
/// explosion at a nanometre-penetration interface) is fixed
/// in cycle 10: EPA faces wind from the seed centroid, not
/// the boundary-sitting origin, under a named 512-face cap.
/// The threshold stays at
/// 50:1 inclusive because sliding heavy-on-light contact
/// still squirts the light body backward at extreme ratio
/// (measured cycle 10 with coupled-friction QP + speculative
/// contact: light centre ends -2.66 m at 10^4:1, transient
/// penetration 0.017-0.042 m at 10:1..10^4:1, energy
/// decreasing, both bodies rest;
/// the light box also genuinely tips under the sliding heavy
/// box, so no joint-stop behaviour is physical), a
/// pitched-interface tower tips about its ground edge and a
/// tilted-gravity stack shears (cycle 9), a support subset
/// past the 256-point bound is only partially coupled
/// (labelled; measured cycle 10 to degrade layered piles at
/// 100:1 and collapse a 96-box 100:1 tower and a wide
/// 8x8x2 layered pile), and other extreme-ratio
/// geometries/impacts are
/// unmeasured. No ratio threshold
/// separates measured-safe from measured-unsafe: this is a
/// naming line, not a safety boundary below it, and not a
/// refusal — a heavy body that never contacts the light one is
/// fine — so preflight and the rigid run report name the ratio
/// and the risk instead of letting a solver artefact read as
/// physics.
pub const RIGID_MASS_RATIO_WARNING: f64 = 50.0;
/// Collider-spawn deep-overlap warning threshold (refresh cycle
/// 8), as a fraction of the dynamic body's smallest dimension
/// (sphere/capsule diameter, box smallest full extent): a body
/// whose deepest spawn penetration into a static terrain/mesh
/// collider exceeds this fraction is named in preflight
/// (`rigid_collider_spawn_deep_overlap`) and in the rigid run
/// report. Half the smallest dimension is the centre-inside
/// line: for a sphere/capsule probe, penetration past the
/// radius means the probe centre itself is inside the collider
/// solid; for a box corner on a face, penetration past the
/// smallest half extent means the corner is buried deeper than
/// the body's thinnest half-thickness. A resting or shallow
/// spawn contact (penetration at most the threshold, resting
/// penetration ~0) does not warn. Past the line the collider
/// clamp ejects the body along the shortest exit, injecting
/// energy the initial conditions do not contain (measured
/// cycle 7: a sphere spawned inside a closed mesh cube was
/// ejected through the nearest face with only the generic
/// clamp label). A warning, not a refusal: the run still
/// solves, labelled.
pub const RIGID_COLLIDER_SPAWN_DEEP_OVERLAP_FRACTION: f64 = 0.5;
/// Tangential tolerance [m] for a probe/corner point to count as
/// over a static mesh surface (refresh cycle 8 integration): the
/// point's offset from its closest mesh point, measured in the
/// closest triangle's plane, must be within this. Without it, a
/// point below the *plane extension* of a distant open mesh (a
/// deck quad metres away) signs its full Euclidean distance to
/// the far triangle as penetration — the mesh signed distance
/// signs by plane side — which launched a resting stack in the
/// collider clamp and would false-warn the spawn deep-overlap
/// check beside such a deck. Shared by preflight and
/// `blackbird-rigid` so validate and run measure identically.
/// 1 cm is the corner-sampling edge tolerance: a point that far
/// past an edge is beside the surface, not on/inside it; a deep
/// spawn whose closest point is an edge/vertex farther than this
/// tangentially is a stated sampling limit of the warning.
pub const RIGID_MESH_SURFACE_TANGENTIAL_TOLERANCE_M: f64 = 0.01;
/// Resource budgets for the scene solvers whose grids a scene file
/// sizes directly (adversarial cycle 5, siblings of the cycle-4 VLM
/// 1.28 TB abort): each was validated clean at 100000^3 / 10^9 and
/// then aborted allocating, or ran effectively forever. Caps are far
/// above every shipped case (RANS <= 24x12x6, CPU LBM 8x21x4,
/// unsteady 360 steps, terrain 64x64) and sized so the solver's own
/// arrays stay in the hundreds of megabytes at the cap.
pub const MAX_RANS_CELLS: usize = 262_144;
pub const MAX_RANS_ITERATIONS: usize = 100_000;
pub const MAX_LBM_CPU_CELLS: usize = 1_000_000;
pub const MAX_LBM_CPU_STEPS: u32 = 10_000_000;
pub const MAX_UNSTEADY_STEPS: usize = 1_000_000;
/// Mirror of `blackbird_solvers::cht::MAX_CHT_CELLS` (core cannot depend on
/// solvers, so the value is repeated here): the CHT solve factors a dense
/// `n x n` system, and the solver refuses above this cap.
pub const MAX_CHT_CELLS: usize = 2048;
pub const MAX_TERRAIN_SAMPLES: usize = 1_000_000;
/// Per-field cap on aircraft component tessellation counts (wing
/// chord points, fuselage/nacelle stations and radial points,
/// propeller blades): the CAD builders allocate stations x points
/// vertices, so an unbounded count is the same abort class as above.
pub const MAX_COMPONENT_TESSELLATION: usize = 8192;
/// Largest wing dimension [m] a scene may state. A span of 1e308 m
/// validated clean and returned headline coefficients serialized as
/// JSON nulls beside `attached_flow: true` (area overflow,
/// adversarial cycle 5); 1e6 m is already a thousand-kilometre wing,
/// far past any aircraft, and keeps every derived area finite.
pub const MAX_WING_DIMENSION_M: f64 = 1.0e6;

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
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AirfoilSource {
    Naca4 { code: String },
    UiucDat { path: String },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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

/// Wall treatment on the RANS body walls.
///
/// `off` is the sublayer diffusion on every wall face, `log` is the classic log
/// law applied only where the first cell centre is in the log layer
/// (`y+ > 30`), and `scalable` holds the log law at its `y+` limit so the
/// buffer layer (`5 <= y+ < 30`) is covered instead of skipped. Absent means
/// `log`, which is what the airfoil path has always used.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RansWallFunction {
    Off,
    Log,
    Scalable,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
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
    /// Stop once the velocity-change residual is at or below this value.
    /// `0.0` (default) keeps the fixed `iterations` count.
    #[serde(default)]
    pub momentum_residual_tol: f64,
    /// Hard sweep cap used only when `momentum_residual_tol` > 0. `0` = no cap.
    #[serde(default)]
    pub max_iterations: usize,
    /// Wall treatment on the body walls. Absent means the classic log law; the
    /// solver reports which law it ran (`wall_law`) and where the first cells
    /// sit, so the choice is measured, not promised. Null (absent) is not
    /// written, so every existing scene keeps its hash and its numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_function: Option<RansWallFunction>,
    /// Imported Gmsh `.msh` v2 mesh to solve instead of a mesh built in code.
    ///
    /// The path is used as stated (relative to the working directory, or
    /// absolute). Boundary faces are mapped to inlet/outlet/wall/... by their
    /// **physical-group names** in the file, and an unmapped or ungrouped face
    /// is an error, never a silent wall. When this is set the geometry is the
    /// file's, so `ref_chord_m` and `ref_area_m2` are required: a mass-scale
    /// reference derived from a bounding box would be a guess.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_path: Option<String>,
    /// Reference chord [m] for the imported mesh's coefficients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_chord_m: Option<f64>,
    /// Reference area [m^2] for the imported mesh's coefficients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_area_m2: Option<f64>,
    /// Point the pitching moment is taken about, in the mesh's frame [m].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moment_ref_m: Option<[f64; 3]>,
    /// Static pressure [Pa] held on `pressure_inlet` faces of the imported
    /// mesh. `None` leaves such faces at the outlet's level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inlet_pressure_pa: Option<f64>,
    /// Volume flow [m^3/s] imposed on `mass_flow_outlet` faces of the imported
    /// mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_mass_flow: Option<f64>,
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
            momentum_residual_tol: 0.0,
            max_iterations: 0,
            wall_function: None,
            mesh_path: None,
            ref_chord_m: None,
            ref_area_m2: None,
            moment_ref_m: None,
            inlet_pressure_pa: None,
            target_mass_flow: None,
            nx: 24,
            ny: 12,
            nz: 6,
        }
    }
}

fn default_rans_first_height_m() -> f64 {
    5.0e-4
}

/// Conjugate heat transfer (CHT) scene parameters.
///
/// Field-for-field the config of the built-in solver
/// (`blackbird_solvers::cht::ChtConfig`, reached from `scene_run`): a solid
/// wall of `wall_thickness_m` with conductivity `k_solid_w_mk`, held at
/// `t_base_k` on the base and convecting (`h_conv_w_m2k`) to a fluid at
/// `t_fluid_inf_k`. Every field defaults, so `{"kind":"cht"}` is the shipped
/// aluminium-wall case the solver's own tests use; a stated field replaces
/// only itself. Physical validity (positive finite values, at least two
/// solid cells) is refused by name in preflight and by the solver.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ChtParams {
    #[serde(default = "default_cht_wall_thickness_m")]
    pub wall_thickness_m: f64,
    #[serde(default = "default_cht_k_solid_w_mk")]
    pub k_solid_w_mk: f64,
    #[serde(default = "default_cht_h_conv_w_m2k")]
    pub h_conv_w_m2k: f64,
    #[serde(default = "default_cht_t_base_k")]
    pub t_base_k: f64,
    #[serde(default = "default_cht_t_fluid_inf_k")]
    pub t_fluid_inf_k: f64,
    #[serde(default = "default_cht_n_solid_cells")]
    pub n_solid_cells: usize,
}

impl Default for ChtParams {
    fn default() -> Self {
        Self {
            wall_thickness_m: default_cht_wall_thickness_m(),
            k_solid_w_mk: default_cht_k_solid_w_mk(),
            h_conv_w_m2k: default_cht_h_conv_w_m2k(),
            t_base_k: default_cht_t_base_k(),
            t_fluid_inf_k: default_cht_t_fluid_inf_k(),
            n_solid_cells: default_cht_n_solid_cells(),
        }
    }
}

fn default_cht_wall_thickness_m() -> f64 {
    0.02
}

fn default_cht_k_solid_w_mk() -> f64 {
    160.0
}

fn default_cht_h_conv_w_m2k() -> f64 {
    250.0
}

fn default_cht_t_base_k() -> f64 {
    400.0
}

fn default_cht_t_fluid_inf_k() -> f64 {
    288.15
}

fn default_cht_n_solid_cells() -> usize {
    20
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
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

fn default_rigid_gravity_m_s2() -> [f64; 3] {
    [0.0, -9.81, 0.0]
}

fn default_rigid_dt_s() -> f64 {
    1.0 / 60.0
}

/// Collision shape of one rigid body, dimensions only.
///
/// The shapes are the four primitives the UE Chaos take-plan takes first
/// (sphere / box / capsule / plane). The implicit-geometry contract
/// (signed distance + normal, support, bounding box, inertia) lives on
/// these same dimensions in `blackbird-rigid` (step R1); a spec sphere
/// is solid and a spec box is sharp (margin 0) until a spec field says
/// otherwise.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RigidShapeSpec {
    /// Sphere of `radius_m` about the body origin.
    Sphere { radius_m: f64 },
    /// Axis-aligned box in body space, given by its half extents.
    Box { half_extents_m: [f64; 3] },
    /// Capsule: a segment of half-length `half_height_m` along the body
    /// Y axis, swept by a sphere of `radius_m`.
    Capsule { radius_m: f64, half_height_m: f64 },
    /// Infinite plane, stated in **body space** like every other
    /// shape: the surface is the set of body-space points `x` with
    /// `normal . x = offset_m`, and the solid half-space is
    /// `normal . x <= offset_m`. The body's `position_m` then places
    /// that surface in the world, so the world surface satisfies
    /// `normal . (x_world - position_m) = offset_m` — position and
    /// offset add along the normal. A ground at world height `h`
    /// (normal `[0, 1, 0]`) is either `position_m = [0, h, 0]` with
    /// `offset_m = 0`, or `position_m = [0, 0, 0]` with
    /// `offset_m = h`; stating both shifts the surface to `h` plus
    /// the other term. Preflight warns when a plane body states a
    /// non-zero position, naming the surface it actually places.
    Plane { normal: [f64; 3], offset_m: f64 },
}

/// One rigid body as a scene file states it (step R0).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RigidBodySpec {
    /// Unique name within the scene; the solver iterates bodies in
    /// scene order and reports contacts by these names.
    pub name: String,
    /// Mass [kg]. A dynamic body needs a positive finite mass; a static
    /// body may be massless. Preflight and `blackbird-rigid` refuse a
    /// dynamic body with a non-positive or non-finite mass.
    pub mass_kg: f64,
    /// Position of the body origin in world space [m].
    pub position_m: [f64; 3],
    /// Initial linear velocity of the centre of mass [m/s]. Defaults to
    /// rest, so a dropped body states only its position.
    #[serde(default)]
    pub velocity_m_s: [f64; 3],
    /// A static body is never integrated and has inverse mass zero.
    /// Defaults to dynamic.
    #[serde(default)]
    pub is_static: bool,
    /// Collision shape (dimensions only; geometry queries in `blackbird-rigid`).
    pub shape: RigidShapeSpec,
}

/// Kind of rigid joint (steps R6 + cycle 7). Each kind is a mask
/// over the six relative degrees of freedom between two bodies
/// (three linear, three angular), per the take-plan §3.3 6-DOF
/// container idea: `ball` locks the three linear DOF, `hinge` locks
/// linear plus the two angular DOF perpendicular to its axis,
/// `fixed` locks all six, `distance` locks the anchor separation to
/// a rest length (or a stated range), `rope` caps the separation at
/// a maximum (slack below it), `prismatic` locks the two linear DOF
/// perpendicular to its axis plus all angular DOF and leaves the
/// slide along the axis free (with optional slide limits and a
/// compliant slide drive), and `six_dof` is the general per-axis
/// joint: each linear/angular axis of body A's frame is locked
/// unless the scene states a limit range for it, with optional
/// per-axis compliant drives. Joint friction (Coulomb caps) and
/// plasticity (permanent rest-state shift past a yield force or
/// torque) are settings on the kinds they apply to.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RigidJointKindSpec {
    Ball,
    Hinge,
    Fixed,
    Distance,
    Rope,
    Prismatic,
    SixDof,
}

/// One rigid joint as a scene file states it (step R6).
///
/// Anchors are body-local points [m] (body origin = centre of mass
/// for every bounded shape). Fields that do not apply to the stated
/// `kind` must be absent: preflight refuses e.g. angle limits on a
/// ball joint rather than silently ignoring them. The hinge angle
/// is zero in the scene's initial pose, and limits/drive targets
/// are measured from that pose. Compliance is XPBD compliance
/// (Müller et al.): `compliance_m_per_n` is 1/stiffness for the
/// linear constraint, `angular_compliance_rad_per_nm` likewise for
/// the angular constraint; zero (the default) is a rigid joint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RigidJointSpec {
    /// Unique name within the scene; joints are reported by name
    /// (including break state), so duplicates are refused.
    pub name: String,
    pub kind: RigidJointKindSpec,
    /// Name of the first body. Must exist in `bodies` and differ
    /// from `body_b`.
    pub body_a: String,
    /// Name of the second body.
    pub body_b: String,
    /// Anchor point in body A's local frame [m]. Defaults to A's
    /// origin (its centre of mass).
    #[serde(default)]
    pub anchor_a_m: [f64; 3],
    /// Anchor point in body B's local frame [m].
    #[serde(default)]
    pub anchor_b_m: [f64; 3],
    /// Joint axis in body A's local frame (direction only, need not
    /// be unit): the hinge rotation axis or the prismatic slide
    /// axis. Required for `hinge`/`prismatic`, refused for other
    /// kinds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_a: Option<[f64; 3]>,
    /// Joint axis in body B's local frame. Defaults to `axis_a`
    /// (the common case: both bodies state the axis the same way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_b: Option<[f64; 3]>,
    /// Hinge angle limits `[min, max]` [rad] from the initial pose,
    /// each within [-π, π], min <= max. Hinge only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_limits_rad: Option<[f64; 2]>,
    /// Hinge drive target angle [rad] from the initial pose, within
    /// [-π, π]. Requires `drive_compliance_rad_per_nm`. Hinge only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_target_angle_rad: Option<f64>,
    /// Drive compliance [rad/(N·m)], positive finite: the drive is
    /// a torsional spring of stiffness 1/compliance, never a rigid
    /// snap to the target. Hinge only, with a drive target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_compliance_rad_per_nm: Option<f64>,
    /// Rest length [m] for `distance` (equality) and `rope`
    /// (maximum). Defaults to the anchors' initial separation.
    /// Distance/rope only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_length_m: Option<f64>,
    /// Separation range `[min, max]` [m] for `distance` instead of
    /// an equality rest length (a slot with end stops). Mutually
    /// exclusive with `rest_length_m`. Distance only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_limits_m: Option<[f64; 2]>,
    /// Linear XPBD compliance [m/N]; 0 = rigid. Finite, >= 0.
    #[serde(default)]
    pub compliance_m_per_n: f64,
    /// Angular XPBD compliance [rad/(N·m)]; 0 = rigid. Applies to
    /// the hinge axis-alignment and fixed orientation constraints
    /// (and hinge limits). Finite, >= 0. Refused on kinds with no
    /// angular constraint (ball/distance/rope) when non-zero.
    #[serde(default)]
    pub angular_compliance_rad_per_nm: f64,
    /// Break threshold on the joint's constraint force [N]
    /// (|λ|/dt², Müller et al.): past it the joint breaks and
    /// stops constraining. Positive finite when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub break_force_n: Option<f64>,
    /// Break threshold on the joint's constraint torque [N·m].
    /// Hinge/fixed/prismatic/six_dof only (the kinds with an
    /// angular constraint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub break_torque_nm: Option<f64>,
    /// Slide-coordinate limits `[min, max]` [m] for `prismatic`,
    /// measured from the initial pose along `axis_a` (0 = initial
    /// slide position). Finite, min <= max. Prismatic only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slide_limits_m: Option<[f64; 2]>,
    /// Prismatic slide drive target [m] from the initial pose.
    /// Requires `slide_drive_compliance_m_per_n`. Prismatic only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slide_drive_target_m: Option<f64>,
    /// Slide drive compliance [m/N], positive finite: the drive is
    /// a spring of stiffness 1/compliance along the slide axis,
    /// never a rigid snap. Prismatic only, with a drive target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slide_drive_compliance_m_per_n: Option<f64>,
    /// Per-axis linear limits for `six_dof`, in body A's frame:
    /// `[x, y, z]`, each entry either `[min, max]` [m] of relative
    /// anchor offset from the initial pose or `null` for a locked
    /// axis (offset held at 0). Absent entirely = all three axes
    /// locked. Finite, min <= max per axis. Six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_limits_m: Option<[Option<[f64; 2]>; 3]>,
    /// Per-axis angular limits for `six_dof`, in body A's frame:
    /// `[x, y, z]` rotation-vector components [rad] from the
    /// initial relative orientation, `null` = locked axis. Absent
    /// entirely = orientation locked. Each limit within [-π, π],
    /// min <= max. Six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angular_limits_rad: Option<[Option<[f64; 2]>; 3]>,
    /// Six_dof linear drive target offset [m] in body A's frame.
    /// Requires `linear_drive_compliance_m_per_n`. A component on a
    /// locked axis must be 0 (the drive and the lock would fight).
    /// Six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_drive_target_m: Option<[f64; 3]>,
    /// Linear drive compliance [m/N], positive finite (spring
    /// stiffness 1/compliance per driven axis). Six_dof only, with
    /// a drive target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_drive_compliance_m_per_n: Option<f64>,
    /// Six_dof angular drive target [rad], rotation-vector
    /// components in body A's frame. Requires
    /// `angular_drive_compliance_rad_per_nm`; a component on a
    /// locked axis must be 0. Six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angular_drive_target_rad: Option<[f64; 3]>,
    /// Angular drive compliance [rad/(N·m)], positive finite.
    /// Six_dof only, with a drive target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angular_drive_compliance_rad_per_nm: Option<f64>,
    /// Coulomb joint friction cap on the free sliding motion [N]:
    /// prismatic slide, or each free linear axis of a six_dof
    /// joint. The friction impulse per substep opposes the relative
    /// slide velocity and is capped at `friction_force_n * dt`, so
    /// a slide slower than the cap can stick. Finite, >= 0.
    /// Prismatic/six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction_force_n: Option<f64>,
    /// Coulomb joint friction cap on the free rotating motion
    /// [N·m]: hinge axis, ball relative rotation, or each free
    /// angular axis of a six_dof joint. Finite, >= 0.
    /// Ball/hinge/six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction_torque_nm: Option<f64>,
    /// Plastic yield force [N]: when the joint's constraint force
    /// exceeds it, the joint's rest state permanently shifts by
    /// the excess force times the linear compliance (elastic-
    /// perfectly plastic mount deformation; the shift is reported
    /// in the run summary and reset by a fresh run). Requires a
    /// positive `compliance_m_per_n`. All kinds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plastic_yield_force_n: Option<f64>,
    /// Plastic yield torque [N·m]: likewise for the constraint
    /// torque, shifting the rest orientation / hinge zero by the
    /// excess torque times the angular compliance. Requires a
    /// positive `angular_compliance_rad_per_nm`.
    /// Hinge/fixed/prismatic/six_dof only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plastic_yield_torque_nm: Option<f64>,
}

/// Static heightfield terrain collider (step R8): a regular grid
/// of heights over the XZ plane. The solid is below the surface
/// `y = h(x, z)`; outside the footprint
/// (`x` in `[origin_x, origin_x + (cols-1)*spacing_x]`, likewise
/// `z`) there is no terrain. `heights_m` is row-major
/// (`heights_m[row * cols + col]`, row = z index). Contact in the
/// evolution is a contact-point impulse solve with Coulomb
/// friction and torque (limits labelled in the run report).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RigidTerrainSpec {
    /// World XZ of grid sample (row 0, col 0) [m].
    pub origin_xz_m: [f64; 2],
    /// Grid spacing [m] in X and Z, both positive finite.
    pub spacing_xz_m: [f64; 2],
    /// Samples along Z (>= 2).
    pub rows: usize,
    /// Samples along X (>= 2).
    pub cols: usize,
    /// Row-major heights [m], exactly `rows * cols` finite entries.
    pub heights_m: Vec<f64>,
}

/// Static triangle-mesh collider (step R8), in world space.
/// Winding defines the outside: a triangle's outward normal is
/// `(b - a) x (c - a)`. Degenerate (zero-area) triangles are
/// refused by preflight. Contact is the same labelled clamp as
/// terrain.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RigidMeshSpec {
    /// Unique name (shares the body namespace in reports).
    pub name: String,
    /// Vertices [m], finite.
    pub vertices_m: Vec<[f64; 3]>,
    /// Triangles as vertex-index triples, in range, non-degenerate.
    pub triangles: Vec<[u32; 3]>,
}

/// Rigid-body solver parameters.
///
/// A scene carrying these parameters validates through preflight and
/// is solved by the R3 XPBD evolution in `run_scene`, which returns a
/// labelled rigid state summary and zero headline aero coefficients
/// (none are produced) rather than a fabricated result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RigidParams {
    /// Gravity [m/s²] in world space. Defaults to Earth gravity along -Y.
    #[serde(default = "default_rigid_gravity_m_s2")]
    pub gravity_m_s2: [f64; 3],
    /// Fixed substep [s]. Defaults to 1/60 s.
    #[serde(default = "default_rigid_dt_s")]
    pub dt_s: f64,
    /// How many substeps a scene run takes. Defaults to 60 (one second).
    #[serde(default = "default_rigid_steps")]
    pub steps: u32,
    /// Bodies in the scene, in solver iteration order. Empty is refused
    /// by preflight (`rigid_no_bodies`), never defaulted to a body.
    #[serde(default)]
    pub bodies: Vec<RigidBodySpec>,
    /// Joints between bodies (step R6), in solver iteration order.
    /// Empty (the default) is the pre-R6 scene, unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<RigidJointSpec>,
    /// Swept continuous collision detection (step R8 + cycle 7),
    /// opt-in. Default off: pre-R8 scenes parse, hash, and solve
    /// bit-identically. On: body pairs sweep their full rigid
    /// motion (dynamic-vs-dynamic and rotation included,
    /// conservative advancement) with remainder re-sweep after
    /// each hit, and boxes/capsules/spheres sweep their full
    /// rigid motion against terrain/meshes (cycles 9/10,
    /// including motion out of an existing collider contact
    /// toward the obstacle ahead), so a fast body stops at a
    /// thin wall instead of tunnelling.
    #[serde(default, skip_serializing_if = "is_false")]
    pub ccd_enabled: bool,
    /// Static heightfield terrain collider (step R8). Absent is
    /// the pre-R8 scene, unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<RigidTerrainSpec>,
    /// Static triangle-mesh colliders (step R8). Empty is the
    /// pre-R8 scene, unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub static_meshes: Vec<RigidMeshSpec>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn default_rigid_steps() -> u32 {
    60
}

impl Default for RigidParams {
    fn default() -> Self {
        Self {
            gravity_m_s2: default_rigid_gravity_m_s2(),
            dt_s: default_rigid_dt_s(),
            steps: default_rigid_steps(),
            bodies: Vec::new(),
            joints: Vec::new(),
            ccd_enabled: false,
            terrain: None,
            static_meshes: Vec::new(),
        }
    }
}

fn default_gpu_lbm() -> LbmParams {
    LbmParams::gpu_default()
}

/// Solver selected by a scene. `panel_2d` is the default for old scenes
/// and is not serialized, so old scene hashes do not change.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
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
    Cht {
        #[serde(default)]
        cht: ChtParams,
    },
    LbmPoiseuilleCpu {
        #[serde(default = "default_cpu_lbm")]
        lbm: LbmParams,
    },
    GpuLbmBench {
        #[serde(default = "default_gpu_lbm")]
        lbm: LbmParams,
    },
    /// Rigid-body dynamics (`blackbird-rigid`, R3+R5 evolution +
    /// R6 joints built): the scene validates, then `run_scene` solves it and
    /// returns the rigid state summary with zero headline coefficients.
    Rigid {
        #[serde(default)]
        rigid: RigidParams,
    },
    /// A structural FEA solve (`blackbird-structures::StructScene`) run
    /// through the one scene path.
    ///
    /// `scene` is the structure scene itself as JSON. Core keeps it opaque
    /// on purpose: `blackbird-structures` owns the schema and the preflight
    /// (core cannot depend on it, because it depends on core), and
    /// `blackbird-solvers` bridges it. Core's preflight checks only that the
    /// payload is a JSON object; the full structural preflight runs through
    /// `blackbird_solvers::preflight_scene`, which `run_scene`,
    /// `blackbird scene validate` and the script host call.
    ///
    /// Like `rigid` and `cht`, it produces no aero coefficients: the headline
    /// cl/cd/cm stay zero with `attached_flow` false and the results carry a
    /// `structures` block plus a note naming the measured structural values.
    /// Never written for an old scene and never demo-eligible.
    Structures {
        scene: serde_json::Value,
    },
    /// A solver contributed by a loaded extension.
    ///
    /// The core knows nothing about the physics behind `extension`: it
    /// dispatches to the extension host, which either finds the capability
    /// or refuses the run naming the id. `params` is opaque to the core and
    /// belongs to the extension's own schema — the enclosing enum keeps
    /// `deny_unknown_fields`, so a typo in `kind`, `extension` or
    /// `capability` still fails loudly, but the extension's payload is
    /// validated by the extension, not by a schema the core cannot know.
    ///
    /// This variant is never written for a core solver, and never selected
    /// by the demo: a mod solver needs its mod loaded.
    Extension {
        extension: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        capability: Option<String>,
        #[serde(default)]
        params: serde_json::Value,
    },
}

impl SolverChoice {
    pub fn is_panel_2d(&self) -> bool {
        matches!(self, SolverChoice::Panel2d)
    }

    /// Whether this scene runs a solver contributed by an extension.
    pub fn is_extension(&self) -> bool {
        matches!(self, SolverChoice::Extension { .. })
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
    /// `rigid` produces no aero coefficients, so the demo never
    /// auto-selects it either; the demo stays the 6 solved CPU solvers.
    /// `cht` likewise produces temperatures and a heat flux, not aero
    /// coefficients, and `structures` produces displacements and stresses.
    /// An `extension` solver needs its extension loaded, which the demo
    /// cannot promise, so it is never auto-selected.
    pub fn is_demo_eligible(&self) -> bool {
        !matches!(
            self,
            SolverChoice::GpuLbmBench { .. }
                | SolverChoice::Rigid { .. }
                | SolverChoice::Cht { .. }
                | SolverChoice::Structures { .. }
                | SolverChoice::Extension { .. }
        )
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
            SolverChoice::Rigid {
                rigid: Default::default(),
            },
            SolverChoice::Cht {
                cht: Default::default(),
            },
            SolverChoice::Structures {
                scene: serde_json::Value::Null,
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
            SolverChoice::Cht { .. } => "cht",
            SolverChoice::LbmPoiseuilleCpu { .. } => "lbm_poiseuille_cpu",
            SolverChoice::GpuLbmBench { .. } => "gpu_lbm_bench",
            SolverChoice::Rigid { .. } => "rigid",
            SolverChoice::Structures { .. } => "structures",
            // The tag, not the identity: the id lives in the receipt's
            // `solver` label, which is a `String`. `name()` is used where a
            // fixed word is wanted (demo tables, error text).
            SolverChoice::Extension { .. } => "extension",
        }
    }

    /// The solver's full label, for a receipt or a log line.
    ///
    /// Core solvers answer their own name; an extension solver answers
    /// `extension:<id>` (or `extension:<id>/<capability>`), because a
    /// receipt that said only `extension` could not be told apart from any
    /// other mod's run.
    pub fn label(&self) -> String {
        match self {
            SolverChoice::Extension {
                extension,
                capability,
                ..
            } => match capability {
                Some(cap) => format!("extension:{extension}/{cap}"),
                None => format!("extension:{extension}"),
            },
            other => other.name().to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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

/// The wind a case is solved in, as a scene states it.
///
/// Everything here maps one-to-one onto [`crate::wind::WindConfig`], which is
/// the single authority for what a wind may be: this spec adds no limits of its
/// own and its `to_wind_config` delegates to that validator. What it does add is
/// `flight_height_m`, the height the model is flown at, because the shear law
/// and the gust scale are both functions of height and a scene that states a
/// 10 m wind without saying how high the wing is has not said enough to answer
/// with.
///
/// A wing fixed in space does not feel a steady uniform wind, which is why this
/// is not a cosmetic block: the wind vector changes the *relative* air velocity
/// the lattice sees, so it changes the incidence and the effective airspeed.
/// The gust profile changes the incidence per span station, and the mean
/// crosswind is a sideslip `atan2(lateral, airspeed + axial)` that the VLM
/// solves inside its stated band (`WING_SIDESLIP_BAND_DEG`); a wind that asks
/// for more sideslip than that is refused by preflight. What the model still
/// cannot express (wake skew, sideforce, crossflow drag) is named in the
/// results rather than folded in.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindSpec {
    /// Mean wind speed at `reference_height_m` [m/s]. Zero is a stated calm,
    /// which still carries turbulence if `turbulence_intensity` is positive.
    pub mean_speed_m_s: f64,
    /// Direction the wind blows **from**, degrees clockwise from `+x` in the
    /// horizontal plane (meteorological convention). `0` is a headwind for a
    /// model flying toward `+x`; `180` is a tailwind; `90` is a crosswind from
    /// `+z`.
    ///
    /// The `z` component of the mean wind is the VLM's sideslip
    /// (`atan2(lateral, airspeed + axial)`, positive crossflow toward the
    /// lattice's `+y` semispan, which the scene's `+z` span maps to); a scene
    /// whose wind asks for more than `WING_SIDESLIP_BAND_DEG` is refused by
    /// preflight before any solve.
    #[serde(default)]
    pub direction_deg: f64,
    /// Height the mean speed refers to [m].
    #[serde(default = "default_wind_reference_height_m")]
    pub reference_height_m: f64,
    #[serde(default)]
    pub shear: crate::wind::ShearLaw,
    /// Power-law exponent: open country ~0.14, urban ~0.33.
    #[serde(default = "default_wind_power_exponent")]
    pub power_exponent: f64,
    /// Surface roughness length for the log law [m]. Unused by the power law.
    #[serde(default = "default_wind_roughness_m")]
    pub roughness_m: f64,
    /// Turbulence intensity at the reference height, `sigma_u / U_ref`.
    #[serde(default)]
    pub turbulence_intensity: f64,
    /// Integral length scale of the turbulence [m].
    #[serde(default = "default_wind_length_scale_m")]
    pub length_scale_m: f64,
    #[serde(default)]
    pub spectrum: crate::wind::Spectrum,
    /// Height above the ground the model flies at [m]. This is where the shear
    /// law and the gust scale are evaluated.
    pub flight_height_m: f64,
    /// How fast the frozen turbulence is carried past the model [m/s].
    ///
    /// Defaults to the model's own airspeed, which is Taylor's frozen-field
    /// hypothesis and is what turns a temporal gust filter into a spanwise
    /// profile. Stated explicitly only when a caller wants a different transport
    /// speed (a numerically generated field, say).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advection_m_s: Option<f64>,
    /// Seed for the deterministic gust stream. Same seed, same profile.
    #[serde(default)]
    pub seed: u64,
}

fn default_wind_reference_height_m() -> f64 {
    10.0
}
fn default_wind_power_exponent() -> f64 {
    0.14
}
fn default_wind_roughness_m() -> f64 {
    0.03
}
fn default_wind_length_scale_m() -> f64 {
    100.0
}

/// Largest turbulence intensity a boundary layer supports.
///
/// `sigma_u / U` reaches about 0.2 in an urban canyon and is over 1 only in a
/// separation bubble, where "mean flow plus a Gaussian gust" is not a
/// description of the flow any more. Past this the spec is refused instead of
/// generating gusts larger than the airspeed.
pub const WIND_MAX_TURBULENCE_INTENSITY: f64 = 1.0;

/// `sigma_w / sigma_u`, the vertical fraction of the along-wind fluctuation.
///
/// IEC 61400-1 gives `1 : 0.8 : 0.5` for `sigma_u : sigma_v : sigma_w` in a
/// neutral surface layer, and that is what this project's `WindConfig` default
/// uses. It is named here because preflight needs to know how big a *vertical*
/// gust the stated intensity implies before any field is sampled, and the
/// answer is not `turbulence_intensity` itself - the vertical component is half
/// of it. Using the along-wind number there would overstate the upwash.
pub const WIND_SIGMA_W_FRAC: f64 = 0.5;

impl WindSpec {
    /// Checks the numbers this spec adds and then the whole wind through the one
    /// validator that owns it.
    ///
    /// The wind itself is not validated here twice: `to_wind_config` builds the
    /// config and `WindConfig::validate` refuses a bad field by name. What is
    /// checked here is what only a scene knows - that the direction and the
    /// flight height are numbers, and that the turbulence can describe a
    /// boundary layer at all.
    pub fn validate(&self) -> Result<(), SceneError> {
        if !self.direction_deg.is_finite() {
            return Err(SceneError::Validation(format!(
                "wind.direction_deg {} is not a number",
                self.direction_deg
            )));
        }
        if !self.flight_height_m.is_finite() || self.flight_height_m < 0.0 {
            return Err(SceneError::Validation(format!(
                "wind.flight_height_m {} is not a non-negative number (it is where the                  shear law and the gust scale are evaluated)",
                self.flight_height_m
            )));
        }
        if !self.turbulence_intensity.is_finite() || self.turbulence_intensity < 0.0 {
            return Err(SceneError::Validation(format!(
                "wind.turbulence_intensity {} is not a non-negative number",
                self.turbulence_intensity
            )));
        }
        if self.turbulence_intensity > WIND_MAX_TURBULENCE_INTENSITY {
            return Err(SceneError::Validation(format!(
                "wind.turbulence_intensity {} is above {WIND_MAX_TURBULENCE_INTENSITY};                  past that the gusts are larger than the mean flow and 'mean plus a                  Gaussian gust' no longer describes the air",
                self.turbulence_intensity
            )));
        }
        if let Some(v) = self.advection_m_s {
            if !v.is_finite() || v <= 0.0 {
                return Err(SceneError::Validation(format!(
                    "wind.advection_m_s {v} is not a positive number (the frozen gust                      field is carried past the model at this speed)"
                )));
            }
        }
        // Build the config once so a field the wind itself refuses is refused
        // here too, with the same message. The transport speed is this spec's
        // own when stated and a positive probe otherwise: what is being checked
        // is the shear law, the roughness and the length scale, none of which
        // depend on it.
        let probe = self.advection_m_s.unwrap_or(1.0);
        self.to_wind_config(probe)
            .map(|_| ())
            .map_err(|e| SceneError::Validation(format!("wind: {e}")))
    }

    /// Build the [`crate::wind::WindConfig`] this spec describes, with the frozen
    /// turbulence carried past the model at `airspeed_m_s`.
    pub fn to_wind_config(
        &self,
        airspeed_m_s: f64,
    ) -> Result<crate::wind::WindConfig, crate::wind::WindError> {
        let cfg = crate::wind::WindConfig {
            mean_speed_m_s: self.mean_speed_m_s,
            reference_height_m: self.reference_height_m,
            power_exponent: self.power_exponent,
            roughness_m: self.roughness_m,
            shear: self.shear,
            turbulence_intensity: self.turbulence_intensity,
            sigma_v_frac: 0.8,
            sigma_w_frac: WIND_SIGMA_W_FRAC,
            length_scale_m: self.length_scale_m,
            advection_m_s: self.advection_m_s.unwrap_or(airspeed_m_s),
            spectrum: self.spectrum,
            seed: self.seed,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Sun and sky for the viewport, as the scene states it.
///
/// Optional and not written when absent, so an old scene keeps its hash and the
/// viewport keeps its built-in light. When the place and time are present the
/// sun direction comes from [`crate::solar`], so the light in a picture is the
/// light at that place and hour rather than a hand-set angle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    ///
    /// `Option`, because zero is a real speed: a scene that says the air is
    /// still means the shadow does not move, and that is different from a scene
    /// that says nothing. As a plain `f64` the reader could not tell the two
    /// apart and used `> 0.0` as "was it set?", so a stated 0 was quietly
    /// replaced with the built-in 10 m/s - a cloud racing across a scene whose
    /// own weather was calm. Absent keeps the viewport default; absent is also
    /// not written back, so a scene that never mentioned it keeps its hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloud_advection_m_s: Option<f64>,
    /// Full wavelength of the cloud pattern, metres.
    ///
    /// `Option` for the same reason as the advection speed. A stated zero is
    /// refused when there is cloud to draw (see [`Self::validate`]) rather than
    /// silently becoming 400 m.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloud_wavelength_m: Option<f64>,
    /// Scene time, seconds.
    #[serde(default)]
    pub time_s: f64,
}

impl LightingSpec {
    /// Rejects numbers the viewport cannot draw instead of clamping them.
    ///
    /// A non-finite cover used to pass. The test was
    /// `cover.is_finite() && !(0.0..=1.0).contains(&cover)`, so `NaN` made the
    /// first conjunct false and the whole condition false: the scene validated,
    /// the uniform carried `NaN`, the shader's `clamp` propagated it (NaN is
    /// neither `<= 0.0` nor `> 0.0`, so the early return never fired either) and
    /// every lit pixel in the picture became `NaN`. Fail loudly means a cover
    /// that is not a number is refused here, by name.
    pub fn validate(&self) -> Result<(), SceneError> {
        if !self.cloud_cover.is_finite() {
            return Err(SceneError::Validation(format!(
                "lighting.cloud_cover {} is not a number",
                self.cloud_cover
            )));
        }
        if !(0.0..=1.0).contains(&self.cloud_cover) {
            return Err(SceneError::Validation(format!(
                "lighting.cloud_cover {} is outside 0..=1",
                self.cloud_cover
            )));
        }
        for (name, v) in [
            ("cloud_advection_m_s", self.cloud_advection_m_s),
            ("cloud_wavelength_m", self.cloud_wavelength_m),
        ] {
            if let Some(v) = v {
                if !v.is_finite() || v < 0.0 {
                    return Err(SceneError::Validation(format!(
                        "lighting.{name} {v} is not a non-negative number"
                    )));
                }
            }
        }
        if !self.time_s.is_finite() || self.time_s < 0.0 {
            return Err(SceneError::Validation(format!(
                "lighting.time_s {} is not a non-negative number",
                self.time_s
            )));
        }
        // A wavelength of zero is a pattern with no wavelength. Absent is fine -
        // the viewport supplies its own - but a stated zero with cloud in the
        // sky cannot be drawn, so it is refused rather than replaced.
        if self.cloud_cover > 0.0 && self.cloud_wavelength_m == Some(0.0) {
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

/// One extension a case was measured with (`Mods.md` §3.2).
///
/// A pin is a requirement, not a hint: `run` refuses when the id is not
/// loaded, or when the loaded version differs from a stated one. The
/// manifest hash is what makes a case reproducible across a mod author's
/// edits — a version string is a claim, the hash is the bytes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SceneExtensionPin {
    /// Namespaced extension id, for example `user.plasma_vlm`.
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Lower-case hex SHA-256 of the extension's `extension.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    /// A capability the case relies on. `None` means the whole extension.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capability: Option<String>,
}

impl SceneExtensionPin {
    /// Refuses a pin the host could never satisfy, naming the field.
    pub fn validate(&self) -> Result<(), SceneError> {
        if self.id.trim().is_empty() {
            return Err(SceneError::Validation(
                "extensions[].id is empty: pin an id like `user.plasma_vlm`".to_string(),
            ));
        }
        if !self.id.contains('.') {
            return Err(SceneError::Validation(format!(
                "extensions[].id `{}` is not namespaced: use `<namespace>.<name>`",
                self.id
            )));
        }
        if let Some(h) = &self.manifest_sha256 {
            if h.len() != 64 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(SceneError::Validation(format!(
                    "extensions[].manifest_sha256 for `{}` is not 64 hex characters",
                    self.id
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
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
    /// Height above the ground surface the model flies at [m].
    ///
    /// Optional and not written when absent, so an old scene parses unchanged
    /// and keeps its hash. It exists because the air a terrain bends is bent
    /// less the higher you fly: an orographic upwash decays as `exp(-2*pi*z/L)`
    /// with the hill wavelength `L`, so the surface slope is the `z = 0` limit
    /// and not what a wing at altitude sees. It is a scene field rather than a
    /// wing field because a case whose geometry comes from an `aircraft`
    /// assembly has no inline wing to put it on.
    ///
    /// `0` is a stated height (the wing is on the ground, the contact limit);
    /// absent is "the case did not say".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flight_height_m: Option<f64>,
    /// The air the case is solved in. Optional and not written when absent, so
    /// an old scene parses unchanged, keeps its hash and is solved in still air
    /// exactly as before. When present, a solver that consumes wind sees the
    /// mean shear at the flight height and a frozen turbulent gust profile
    /// across the span - see `blackbird-solvers::scene_run::wind_effects`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<WindSpec>,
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
    /// Extensions this case pins (`Mods.md` §3.2).
    ///
    /// Optional in the JSON sense: absent or empty in every scene written
    /// before the extension system existed, so an old scene parses
    /// unchanged and keeps its `canonical_hash()`. A pin is a *requirement*
    /// — "this case was measured with `user.plasma_vlm` 0.2.0" — so a run
    /// whose registry cannot satisfy it refuses rather than quietly solving
    /// the case with whatever is loaded.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<SceneExtensionPin>,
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

    /// Height above ground the case says the model flies at [m], or `None`.
    ///
    /// Three places can state it, and they are the same physical quantity, so
    /// the first one a case states wins:
    ///
    /// 1. [`CaseScene::flight_height_m`] - the one field that works whether the
    ///    geometry comes from an inline `solver` block or an `aircraft`
    ///    assembly;
    /// 2. the inline wing's `ground_height_m`, which is the height the lattice
    ///    already places its ground-effect mirror at;
    /// 3. `wind.flight_height_m`, because a case that states a wind has stated
    ///    where it flies.
    ///
    /// A case that states none of them has not said how high it flies, and a
    /// caller that needs the number (orographic upwash, for one) must refuse
    /// rather than fly the wing at ground level. `0` counts as stated: it is the
    /// contact limit. A mirror plane at `0` is a separate matter, and the VLM
    /// refuses that itself.
    pub fn flight_height_agl_m(&self) -> Option<f64> {
        let stated = |h: &f64| h.is_finite() && *h >= 0.0;
        self.flight_height_m
            .filter(stated)
            .or_else(|| match &self.solver {
                SolverChoice::Vlm { wing } | SolverChoice::Propwash { wing, .. } => {
                    // Below the mirror, `ground_height_m` is a different matter:
                    // zero puts the image plane on the lattice, which is
                    // singular, so only a positive height is a height here.
                    wing.ground_height_m.filter(|h| h.is_finite() && *h > 0.0)
                }
                _ => None,
            })
            .or_else(|| {
                self.wind
                    .as_ref()
                    .map(|w| w.flight_height_m)
                    .filter(stated)
            })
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
/// Incidence past which an attached-flow method has no basis, degrees.
///
/// Both the 2-D panel method and the 3-D vortex lattice solve a linear
/// attached-flow problem whose answer is proportional to `sin(alpha)`. Past
/// static stall that is not an approximation of the flow, it is a different and
/// much too large number. `panel_2d` draws this line from its own
/// boundary-layer solution; the lattice has no separation model at all, so it
/// cannot draw a better line and must not draw a later one.
///
/// It lives in `core` because two places must agree on it and neither owns the
/// other: the solver decides the `attached_flow` flag, and preflight warns a
/// scene whose terrain upwash or gust already puts a station past the band
/// before any solve runs. Two constants would eventually drift.
pub const ATTACHED_FLOW_BAND_DEG: f64 = 12.5;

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
    /// What the run's numbers are worth: the mesh they came from, the gates
    /// that ran, and the ones that were skipped.
    ///
    /// Without it a stored receipt cannot be told apart from a validated one:
    /// `status: "completed"` says the solver finished, not that its answer was
    /// checked against anything. Additive and optional, so a receipt written
    /// before this field parses unchanged and reads as "no note recorded".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_note: Option<GateNote>,
    /// Extensions that affected this run (`Mods.md` §2.2).
    ///
    /// Skipped when empty, so an unmodded receipt is byte-identical to the
    /// one written before the extension system existed and its SHA-256 does
    /// not move. An entry with an `override` or `wrap` capability means the
    /// run's numbers came through mod code, and the receipt says `MODDED`
    /// in `gate_note.gates_skipped` as well.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions_applied: Vec<AppliedExtension>,
    /// Where a remote worker ran this solve (`docs/remote-worker.md`).
    ///
    /// Absent for a local run and skipped when `None`, so local receipt bytes
    /// and their SHA-256 do not move. The headline coefficients and
    /// `results_hash` are the solver's own; this block only says which
    /// machine and build produced them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<WorkerIdentity>,
}

/// Identity of the remote worker that ran a job.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WorkerIdentity {
    pub host: String,
    pub blackbird_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blackbird_commit: Option<String>,
    pub gpu_adapter: String,
    pub profile: String,
}

/// The gate bookkeeping a receipt carries (S7).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GateNote {
    /// Cells in the mesh the coefficients were measured on, when the run has a
    /// mesh. `None` for a closed-form or lattice-only answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_cells: Option<usize>,
    /// Gates that ran and are reported by this run.
    #[serde(default)]
    pub gates_run: Vec<String>,
    /// Gates that did not run or did not pass, with the measured reason. A
    /// non-empty list here is the difference between "measured" and "valid".
    #[serde(default)]
    pub gates_skipped: Vec<String>,
    /// The published number the run is measured against, or `"none"`.
    #[serde(default)]
    pub reference: String,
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

    /// A stated zero cloud speed is a fact, not a missing value.
    ///
    /// The two fields used to be plain `f64` with `#[serde(default)]`, so
    /// "absent" and "zero" were the same bits and the viewport used `> 0.0` as
    /// its "was it set?" test. A scene whose own weather was calm therefore drew
    /// a cloud shadow racing at the built-in 10 m/s, with nothing on screen or in
    /// the report saying the number had been replaced. As `Option` the three
    /// states are distinct, and an absent field is no longer written back, so a
    /// scene that never mentioned it keeps its hash.
    ///
    /// The cover itself used to accept `NaN`: the guard was
    /// `cover.is_finite() && !(0.0..=1.0).contains(cover)`, so a non-finite cover
    /// made the whole condition false and validated through to a `NaN` light in
    /// every lit pixel. It is refused here by name.
    /// A scene can state the air it is solved in, and the block is optional.
    ///
    /// `wind` used to be unreachable from a scene: `core::wind` was real code
    /// with two CLI demos as its only callers, so a case could not say the model
    /// was flying through 8 m/s of sheared, turbulent air even though the
    /// machinery to sample exactly that existed. This gate is about the
    /// contract, not the solve (the solve is gated in
    /// `blackbird-solvers::scene_run`):
    ///
    /// - absent means absent: not written back, so an old scene keeps its hash;
    /// - present means the wind's own validator decides, with its field names;
    /// - a turbulence intensity above the pointed band is refused rather than
    ///   generating gusts larger than the mean flow;
    /// - a flight height that is not a number is refused, because it is where
    ///   the shear law and the gust scale are evaluated.
    #[test]
    fn a_scene_can_state_the_air_it_is_solved_in() {
        let base = r#""schema_version":"0.1.0","case_name":"airfoil-wind",
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},"#;

        let silent: CaseScene =
            serde_json::from_str(&format!(r#"{{{base}"airfoil":{{"kind":"naca4","code":"0012"}}}}"#))
                .unwrap();
        assert!(silent.wind.is_none());
        let back = serde_json::to_string(&silent).unwrap();
        assert!(
            !back.contains("\"wind\""),
            "an absent wind block must not be written back: {back}"
        );

        let windy: CaseScene = serde_json::from_str(&format!(
            r#"{{{base}"wind":{{"mean_speed_m_s":8.0,"direction_deg":20.0,
               "flight_height_m":30.0,"turbulence_intensity":0.12,
               "length_scale_m":120.0,"seed":11}}}}"#
        ))
        .unwrap();
        let spec = windy.wind.expect("wind parsed");
        spec.validate().expect("a real boundary layer");
        assert_eq!(spec.shear, crate::wind::ShearLaw::Power, "power is the default");
        assert_eq!(spec.spectrum, crate::wind::Spectrum::Dryden);
        assert_eq!(spec.advection_m_s, None, "unstated means Taylor, i.e. the airspeed");

        // The config the solver will actually build, at a stated 30 m/s.
        let cfg = spec.to_wind_config(30.0).unwrap();
        assert_eq!(cfg.advection_m_s, 30.0, "unstated advection is the model airspeed");
        let at_30 = cfg.mean_speed_at(30.0);
        let at_10 = cfg.mean_speed_at(10.0);
        println!("wind: 8 m/s at 10 m gives {at_30:.3} m/s at 30 m (power 0.14)");
        assert!(
            at_30 > at_10,
            "a power-law shear must speed up with height: {at_10} -> {at_30}"
        );

        // An explicit advection wins over the airspeed.
        let mut stated = spec;
        stated.advection_m_s = Some(5.0);
        assert_eq!(stated.to_wind_config(30.0).unwrap().advection_m_s, 5.0);

        // Refusals, each naming its field.
        for (label, bad) in [
            (
                "turbulence",
                WindSpec {
                    turbulence_intensity: 1.5,
                    ..spec
                },
            ),
            (
                "height",
                WindSpec {
                    flight_height_m: f64::NAN,
                    ..spec
                },
            ),
            (
                "direction",
                WindSpec {
                    direction_deg: f64::INFINITY,
                    ..spec
                },
            ),
            (
                "advection",
                WindSpec {
                    advection_m_s: Some(0.0),
                    ..spec
                },
            ),
            (
                "roughness",
                WindSpec {
                    roughness_m: 0.0,
                    ..spec
                },
            ),
        ] {
            let err = bad.validate().expect_err(&format!("{label} must be refused"));
            println!("wind refused {label}: {err}");
        }
    }

    #[test]
    fn a_stated_zero_cloud_speed_is_not_the_same_as_unset() {
        let stated: LightingSpec =
            serde_json::from_str(r#"{"cloud_cover":0.5,"cloud_advection_m_s":0.0}"#).unwrap();
        stated.validate().expect("still air is an allowed sky");
        assert_eq!(stated.cloud_advection_m_s, Some(0.0));
        assert_eq!(stated.cloud_wavelength_m, None);

        let silent: LightingSpec = serde_json::from_str(r#"{"cloud_cover":0.5}"#).unwrap();
        assert_eq!(silent.cloud_advection_m_s, None);
        assert_ne!(
            stated.cloud_advection_m_s, silent.cloud_advection_m_s,
            "a calm sky and an unstated sky must not be the same value"
        );

        // Round trip: what was absent stays absent, what was stated stays stated.
        let back = serde_json::to_string(&silent).unwrap();
        assert!(
            !back.contains("cloud_advection_m_s"),
            "an absent speed must not be written back as 0: {back}"
        );
        let back = serde_json::to_string(&stated).unwrap();
        assert!(
            back.contains(r#""cloud_advection_m_s":0.0"#),
            "a stated zero must survive: {back}"
        );

        // A non-finite cover is refused rather than poisoning the render.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let spec = LightingSpec {
                cloud_cover: bad,
                ..serde_json::from_str::<LightingSpec>("{}").unwrap()
            };
            let err = spec.validate().expect_err("a non-finite cover must be refused");
            println!("lighting refused cloud_cover {bad} -> {err}");
        }
        // And a non-finite or negative advection, now that it is optional.
        let spec = LightingSpec {
            cloud_advection_m_s: Some(f64::NAN),
            ..serde_json::from_str::<LightingSpec>("{}").unwrap()
        };
        assert!(spec.validate().is_err());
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
        assert!(!SolverChoice::Cht {
            cht: Default::default()
        }
        .is_demo_eligible());
        assert_eq!(
            SolverChoice::demo_eligible_solver_names(),
            vec!["panel_2d", "vlm", "propwash", "unsteady", "rans", "lbm_poiseuille_cpu"]
        );
    }

    #[test]
    fn solver_choice_cht_round_trips_and_defaults() {
        // Bare tag: every field defaults, like the `rans` variant's default.
        let bare: SolverChoice = serde_json::from_str(r#"{"kind":"cht"}"#).unwrap();
        assert_eq!(
            bare,
            SolverChoice::Cht {
                cht: ChtParams::default()
            }
        );
        assert_eq!(bare.name(), "cht");
        assert_eq!(bare.label(), "cht");

        // Stated fields map field-for-field onto the solver's ChtConfig.
        let raw = r#"{"kind":"cht","cht":{"wall_thickness_m":0.02,"k_solid_w_mk":160.0,"h_conv_w_m2k":250.0,"t_base_k":400.0,"t_fluid_inf_k":288.15,"n_solid_cells":20}}"#;
        let stated: SolverChoice = serde_json::from_str(raw).unwrap();
        let SolverChoice::Cht { cht } = &stated else {
            panic!("expected the cht solver");
        };
        assert_eq!(cht.wall_thickness_m, 0.02);
        assert_eq!(cht.k_solid_w_mk, 160.0);
        assert_eq!(cht.h_conv_w_m2k, 250.0);
        assert_eq!(cht.t_base_k, 400.0);
        assert_eq!(cht.t_fluid_inf_k, 288.15);
        assert_eq!(cht.n_solid_cells, 20);

        // Round trip: serializes back under the same tag and parses equal.
        let out = serde_json::to_string(&stated).unwrap();
        assert!(out.contains(r#""kind":"cht""#), "{out}");
        let back: SolverChoice = serde_json::from_str(&out).unwrap();
        assert_eq!(stated, back);

        // A partial block defaults the unstated fields.
        let partial: SolverChoice =
            serde_json::from_str(r#"{"kind":"cht","cht":{"n_solid_cells":5}}"#).unwrap();
        let SolverChoice::Cht { cht } = &partial else {
            panic!("expected the cht solver");
        };
        assert_eq!(cht.n_solid_cells, 5);
        assert_eq!(cht.k_solid_w_mk, ChtParams::default().k_solid_w_mk);

        // Unknown fields still fail loudly (deny_unknown_fields).
        assert!(
            serde_json::from_str::<SolverChoice>(
                r#"{"kind":"cht","cht":{"bogus":1.0}}"#
            )
            .is_err()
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

    /// Adversarial cycle 4: a typo'd field (`windd`, `veloctiy_m_s`,
    /// `stepss`, `iteration_settings`) was silently dropped and the
    /// scene solved a different problem than the file stated.
    #[test]
    fn unknown_scene_fields_are_refused_by_name() {
        for (raw, field) in [
            (
                r#"{"schema_version":"0.1.0","case_name":"x","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"windd":{}}"#,
                "windd",
            ),
            (
                r#"{"schema_version":"0.1.0","case_name":"x","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0,"machh":0.5}}"#,
                "machh",
            ),
            (
                r#"{"schema_version":"0.1.0","case_name":"x","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rigid","rigid":{"stepss":6000,"bodies":[]}}}"#,
                "stepss",
            ),
            (
                r#"{"schema_version":"0.1.0","case_name":"x","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rigid","rigid":{"bodies":[{"name":"crate","mass_kg":1.0,"position_m":[0,1,0],"veloctiy_m_s":[50,0,0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}]}}}"#,
                "veloctiy_m_s",
            ),
        ] {
            let err = CaseScene::from_json_str(raw).expect_err("unknown field must refuse");
            assert!(
                err.to_string().contains(field),
                "error must name {field}: {err}"
            );
        }
    }

    /// Cycle 6 float persistence: serde_json prints f64 with ryu's
    /// shortest exact decimal, but its default parser is NOT correctly
    /// rounded for every input (cycle 5 measured cd
    /// 1.9467321829381485 reloading 1 ulp low through a `Value`), so a
    /// persisted float could quietly change across a restart and a
    /// reloaded scene could hash differently from the submitted one.
    /// The workspace enables serde_json's `float_roundtrip` feature
    /// (correctly-rounded parsing); this pins bit-exact round-trips
    /// for adversarial values, random bit patterns, the typed scene /
    /// receipt fields, and both hashes. Non-finite values are out of
    /// scope by construction: serde_json writes them as `null`.
    #[test]
    fn persisted_floats_round_trip_bit_exactly_and_hashes_do_not_move() {
        // The cycle-5 async-LBM coefficients, plus classic hard cases.
        let adversarial: [f64; 14] = [
            1.9467321829381485,
            0.016267546307702215,
            -6.920632245055456e-06,
            0.1,
            1.0 / 3.0,
            std::f64::consts::PI,
            -0.0,
            5e-324,                  // smallest subnormal
            2.2250738585072014e-308, // smallest normal
            f64::MAX,
            f64::MIN,
            1e23,
            123456789.12345679,
            9007199254740993.0, // 2^53 + 1, not representable
        ];
        // Deterministic random bit patterns (splitmix-style LCG);
        // finite only, since non-finite serializes as null.
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut randoms: Vec<f64> = Vec::new();
        while randoms.len() < 20_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = f64::from_bits(state ^ (state >> 29));
            if v.is_finite() {
                randoms.push(v);
            }
        }
        for v in adversarial.iter().chain(randoms.iter()) {
            let text = serde_json::to_string(v).unwrap();
            let back: f64 = serde_json::from_str(&text).unwrap();
            assert_eq!(
                back.to_bits(),
                v.to_bits(),
                "typed f64 round-trip shifted {v:?} via {text}"
            );
            // The `Value` path every persisted results/outcome blob takes.
            let value = serde_json::json!({ "cd": v });
            let text = serde_json::to_string(&value).unwrap();
            let back: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(
                back["cd"].as_f64().unwrap().to_bits(),
                v.to_bits(),
                "Value round-trip shifted {v:?} via {text}"
            );
        }
        // f32 fields (the daemon queue's `progress`) take the same path.
        let mut state32: u32 = 0x1234_5678;
        let mut checked32 = 0;
        while checked32 < 20_000 {
            state32 = state32.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = f32::from_bits(state32 ^ (state32 >> 13));
            if !v.is_finite() {
                continue;
            }
            let text = serde_json::to_string(&v).unwrap();
            let back: f32 = serde_json::from_str(&text).unwrap();
            assert_eq!(
                back.to_bits(),
                v.to_bits(),
                "f32 round-trip shifted {v:?} via {text}"
            );
            checked32 += 1;
        }

        // A scene carrying the cycle-5 value in a typed field: parse,
        // hash, serialize, reparse — hash and bits must not move, or
        // a restarted queue would dedupe/resubmit under a new job id.
        let raw = r#"{"schema_version":"0.1.0","case_name":"ulp","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":1.9467321829381485,"reynolds_number":123456789.12345679,"mach":0.016267546307702215}}"#;
        let scene = CaseScene::from_json_str(raw).unwrap();
        assert_eq!(
            scene.operating_point.angle_of_attack_deg.to_bits(),
            1.9467321829381485_f64.to_bits(),
            "scene text must parse to the stated value, not 1 ulp low"
        );
        let hash = scene.canonical_hash().unwrap();
        let reloaded = CaseScene::from_json_str(&serde_json::to_string(&scene).unwrap()).unwrap();
        assert_eq!(reloaded.canonical_hash().unwrap(), hash);
        assert_eq!(
            reloaded.operating_point.reynolds_number.to_bits(),
            scene.operating_point.reynolds_number.to_bits()
        );

        // Receipt headline coefficients + results hash: recomputing the
        // hash over the reloaded results must reproduce the stored one.
        let results = serde_json::json!({ "cd": 1.9467321829381485, "cl": 0.016267546307702215 });
        let receipt = RunReceipt {
            run_id: "run-ulp".to_string(),
            scene_hash: hash,
            solver: "panel_2d".to_string(),
            solver_version: "0.1.0".to_string(),
            seed: 0,
            host_gpu: "cpu".to_string(),
            status: "completed".to_string(),
            results_hash: sha256_hex(&serde_json::to_vec(&results).unwrap()),
            headline_coefficients: HeadlineCoefficients {
                cl: 0.016267546307702215,
                cd: 1.9467321829381485,
                cm: -6.920632245055456e-06,
                attached_flow: true,
            },
            gate_note: None,
            extensions_applied: Vec::new(),
            worker: None,
        };
        let back: RunReceipt =
            serde_json::from_str(&serde_json::to_string(&receipt).unwrap()).unwrap();
        assert_eq!(
            back.headline_coefficients.cd.to_bits(),
            receipt.headline_coefficients.cd.to_bits()
        );
        assert_eq!(
            back.headline_coefficients.cl.to_bits(),
            receipt.headline_coefficients.cl.to_bits()
        );
        assert_eq!(
            back.headline_coefficients.cm.to_bits(),
            receipt.headline_coefficients.cm.to_bits()
        );
        let results_back: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&results).unwrap()).unwrap();
        assert_eq!(
            sha256_hex(&serde_json::to_vec(&results_back).unwrap()),
            receipt.results_hash,
            "results_hash must still verify after a persist/reload cycle"
        );
    }
}
