//! One run path for every scene solver.
//!
//! CLI, daemon, and script host all call `run_scene`. This module owns
//! airfoil loading, the solver call, the results JSON, the result hash,
//! and the receipt. Adapters stay thin.
//!
//! GPU LBM is not here: `blackbird-solvers` must not depend on
//! `blackbird-gpu`. Adapters handle `gpu_lbm_bench` themselves and reuse
//! `build_receipt` plus `gpu_lbm_results` only through their own glue.

use std::cell::RefCell;
use std::path::Path;

use blackbird_core::scene::{AirfoilSource, HeadlineCoefficients, SolverChoice, sha256_hex};
use blackbird_core::{
    Airfoil, CaseScene, ComponentKind, ComponentParams, EngineKind, LbmParams, RansModelChoice,
    RansWallFunction, RunReceipt, WindField,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::aircraft::{
    aircraft_to_propeller_config, aircraft_to_vlm_config, aircraft_wing_stations,
    assembly_freestream_m_s, assembly_mean_chord_m, assembly_wing_angles,
    propeller_engine_names,
};
use crate::cht::{ChtConfig, solve_conjugate_heat_transfer};
use crate::extension::{parse_solver_answer, SceneExtensionHost};
use crate::hook_wire::{HookId, HostHooks, HookAddresses, resolve_hook_addresses};
use crate::neuralfoil::NeuralFoilSurrogate;
use crate::panel_2d::{Panel2dConfig, solve_airfoil_2d_with_hooks};
use crate::propulsion::{PropellerConfig, solve_propwash_vlm_with_hooks};
use crate::rans::{RansConfig, RansError, RansModel, solve_rans_3d_cancellable};
use crate::solver_closure::{
    IblTransitionHook, Panel2dHooks, PostStallHook, PropulsionHooks, RansHooks,
    StationIncidenceHook, TurbulenceClosureHook, VlmHooks, WakeVelocityHook, WallLawHook,
};
use crate::unsteady::{UnsteadyPitchConfig, solve_unsteady_pitch_gust};
use crate::unstructured_rans::{
    UnstructuredFluidMesh, UnstructuredRansConfig, UnstructuredRansError,
    solve_unstructured_rans_cancellable_with_hooks,
};
use crate::vlm::{VlmWingConfig, solve_vlm_wing_with_options};

#[derive(Debug, Error)]
pub enum SceneRunError {
    #[error("scene hash failed: {0}")]
    SceneHash(String),
    #[error("atmosphere failed: {0}")]
    Atmosphere(String),
    #[error("terrain failed: {0}")]
    Terrain(String),
    #[error(
        "the scene names {hill_amplitude_m} m hills with a {hill_wavelength_m} m wavelength but \
         does not say how high the wing flies, so the orographic upwash cannot be computed: an \
         orographic upwash decays as exp(-2*pi*z/L) with height z and the surface slope is the \
         z = 0 limit, not the airspeed a flying wing sees. Set the wing's ground_height_m (the \
         height the lattice already places its mirror at), or wind.flight_height_m"
    )]
    TerrainNeedsFlightHeight {
        hill_amplitude_m: f64,
        hill_wavelength_m: f64,
    },
    #[error("preflight blocker {code}: {message}")]
    Preflight { code: String, message: String },
    #[error("reading UIUC .dat file '{path}': {source}")]
    ReadDat { path: String, source: std::io::Error },
    #[error("airfoil load failed: {0}")]
    Airfoil(String),
    #[error("aircraft assembly error: {0}")]
    Aircraft(String),
    #[error("panel_2d solve failed: {0}")]
    Panel(String),
    #[error("vlm solve failed: {0}")]
    Vlm(String),
    #[error(
        "the scene states a wind but the solver could not apply it: {0}. \
         Refusing rather than returning the still-air coefficients under a \
         weather block; fix the wind fields this message names"
    )]
    Wind(String),
    #[error(
        "propwash solves an unswept, flat lattice and cannot consume the wing's \
         sweep_deg {sweep_deg} / dihedral_deg {dihedral_deg}: remove them from \
         solver.propwash.wing, or use the vlm solver, which solves a station list"
    )]
    PropwashWingPlanform { sweep_deg: f64, dihedral_deg: f64 },
    #[error("propwash solve failed: {0}")]
    Propwash(String),
    #[error("unsteady solve failed: {0}")]
    Unsteady(String),
    #[error(
        "unsteady gust case does not say where it flies: set {field} in solver.unsteady \
         (the Dryden scale length is Lw = h and the RMS gust is 0.1 x the 20 ft wind), \
         or set enable_gust to false"
    )]
    UnsteadyGustWeather { field: &'static str },
    #[error("rans solve failed: grid {nx}x{ny}x{nz} is invalid")]
    RansInvalidGrid { nx: usize, ny: usize, nz: usize },
    #[error("lbm_poiseuille_cpu solve failed: grid {nx}x{ny}x{nz} is invalid")]
    LbmInvalidGrid { nx: u32, ny: u32, nz: u32 },
    #[error("lbm_poiseuille_cpu solve failed: {0}")]
    LbmSolve(String),
    #[error("rans solve failed: {0}")]
    RansSolve(String),
    #[error("reading the RANS mesh '{path}': {source}")]
    ReadRansMesh {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "the RANS scene imports the mesh '{path}' but states no {field}, so the coefficients have \
         no mass scale. The imported geometry is the file's, not a generated body: add \
         {field} to the scene's solver block (the mesh's own chord in metres), instead of letting \
         the solver guess a reference length from a bounding box"
    )]
    RansImportNeedsReference {
        path: String,
        field: &'static str,
    },
    #[error("gpu_lbm_bench is handled by the adapter (blackbird-gpu), not by run_scene")]
    GpuHandledByAdapter,
    #[error(
        "`{address}` is an extension capability, and nothing in this process is loaded to \
         answer it: the host that booted an extension calls `run_scene_with_extensions`, \
         which answers it before the solve. Load the extension (`blackbird ext load`, or a \
         `standard` boot which loads `extensions/`), or change the scene's `solver` back to a \
         first-party one"
    )]
    ExtensionNotHosted { address: String },
    /// The extension *host* could not resolve the scene's request: the
    /// named extension is not loaded, declares no solver, declares several,
    /// or its answer was refused at the ABI boundary. The host writes the
    /// sentence; this variant carries it without losing the address.
    #[error("extension `{address}` could not answer this scene: {reason}")]
    ExtensionRefused { address: String, reason: String },
    /// The extension ran and answered with something this crate cannot
    /// receipt: a malformed object, a misspelled coefficient, or a
    /// non-finite number. Distinct from [`Self::ExtensionRefused`] because
    /// the mod is the one that has to change.
    #[error("extension `{address}` gave an unusable answer: {reason}")]
    ExtensionOutput { address: String, reason: String },
    #[error("rigid scene failed validation: {0}")]
    Rigid(String),
    #[error("structures solve failed: {0}")]
    Structures(String),
    #[error("cht solve failed: {0}")]
    Cht(String),
    #[error("result serialization failed: {0}")]
    Serialize(String),
    #[error(
        "solver '{solver}' produced non-finite headline coefficients (cl {cl}, cd {cd}, \
         cm {cm}): the stated geometry/operating point overflowed f64, so no finite \
         result exists and returning it would serialize the coefficients as JSON \
         nulls beside a success receipt. Bring the wing dimensions and operating \
         point back to physical scales"
    )]
    NonFiniteHeadline {
        solver: String,
        cl: f64,
        cd: f64,
        cm: f64,
    },
    /// The caller's `CancelToken` fired. Solvers with an iteration/step
    /// loop (structured and unstructured RANS, CPU LBM) stop at the next
    /// boundary; the short direct solvers (panel, VLM, propwash,
    /// unsteady) finish their solve first and the result is discarded
    /// here instead of being receipted. Either way no coefficients are
    /// returned for a cancelled run.
    #[error("run cancelled: {0}")]
    Cancelled(String),
    #[error("demo selection refused: {0}")]
    DemoSelection(String),
}

#[derive(Debug, Clone)]
pub struct SceneRunOutput {
    pub receipt: RunReceipt,
    pub results: Value,
    /// Real residual where the solver gives one (RANS). `0.0` means not tracked.
    pub residual: f64,
}

/// The address a scene *asked for*, for a refusal that names it.
///
/// An `Extension` solver names an extension id, and only the host's manifests
/// say which capability answers it, so before resolution the label is the
/// id the scene stated. That is still the useful thing to print: it is what
/// the author typed.
fn extension_request_label(solver: &SolverChoice) -> String {
    match solver {
        SolverChoice::Extension {
            extension,
            capability,
            ..
        } => match capability {
            Some(capability) => format!("solver:{capability}"),
            None => format!("solver:{extension}"),
        },
        other => crate::extension::builtin_solver_address(other)
            .unwrap_or("solver:builtin.?")
            .to_string(),
    }
}

/// The opaque payload the scene attached to an extension solver.
fn extension_params(solver: &SolverChoice) -> Value {
    match solver {
        SolverChoice::Extension { params, .. } => params.clone(),
        _ => Value::Null,
    }
}

/// The sweep and dihedral to report beside a solve, in degrees.
///
/// Whichever source built the solver config also owns the planform: an assembly
/// wins over the inline wing, so its angles win too. There is no default. An
/// assembly with no usable wing used to report `(0.0, 0.0)`, which is a claim
/// that the lattice solved an unswept flat sheet - the exact substitution the
/// swept-wing work removed. Refusing is the honest answer; in practice the
/// config builder has already failed by then.
fn reported_wing_angles(
    scene: &CaseScene,
    inline: (f64, f64),
) -> Result<(f64, f64), SceneRunError> {
    match &scene.aircraft {
        Some(assembly) => assembly_wing_angles(assembly).ok_or_else(|| {
            SceneRunError::Aircraft(
                "the aircraft assembly has no wing, so the planform the lattice solved cannot \
                 be reported; add a wing component, or remove the assembly and state the wing \
                 inline"
                    .to_string(),
            )
        }),
        None => Ok(inline),
    }
}

/// Orographic upwash from a scene's terrain, one incidence increment per span
/// station, in radians.
///
/// `Ok(None)` covers both "the case names no terrain" and "the terrain is flat",
/// so a flat ground takes the no-terrain solve and lands on the same bits.
///
/// The model is the linearised potential-flow solution for the ground the case
/// actually states: the boundary slope convolved with the half-space Poisson
/// kernel, `Terrain::orographic_incidence_rad`. Ground that rises ahead of the
/// wing pushes air up, and each Fourier component of the surface decays as
/// `exp(-|k| z)` at height `z`, so a single scalar `exp(-2*pi*z/L)` is only the
/// answer for a ground with one ripple in it. `Terrain::analytic` sums three, and
/// applying the fundamental's factor to all of them kept 57 % / 204 % / 554 % of
/// the field's peak upwash too much at 10 / 30 / 60 m (`ground` gates).
///
/// It used to be `atan(dh/dx)` alone - the `z = 0` (contact) limit - and then
/// fly the wing there. On a 43 degree hillside that asked the lattice for 45.8
/// degrees of upwash at `alpha = 5` and the run answered `cl 3.60` as if it
/// described a wing. The height is a stated number, never a default: a hill case
/// that does not say how high it flies is refused, because the surface slope is
/// not the airspeed a wing at altitude sees.
///
/// The station is probed at the quarter chord, where the lattice puts its moment
/// reference. That is a point sample of a field the wing spans across, and the
/// chord is short against a hill wavelength, so it is stated rather than hidden.
///
/// `z` is measured from the terrain's mean plane, which is what the linear
/// solution is linearised about, so the height stated is a height above mean
/// ground and not the clearance over the crest directly below a station. At
/// `A << L` the two differ by a small fraction of the amplitude; at steep hills
/// it is one reason this stays a first-order model and not a terrain solver.
fn terrain_station_incidence(
    scene: &CaseScene,
    cfg: &VlmWingConfig,
) -> Result<Option<TerrainUpwash>, SceneRunError> {
    let Some(spec) = scene.terrain.as_ref() else {
        return Ok(None);
    };
    // `TerrainSpec::to_terrain` is the one authority for what a terrain may be.
    // Preflight blocks a bad spec first; a direct dispatch still refuses rather
    // than quietly solving flat ground.
    let terrain = spec
        .to_terrain()
        .map_err(|e| SceneRunError::Terrain(format!("{e}")))?;
    if terrain.nx < 2 || !terrain.extent_m.is_finite() || terrain.extent_m <= 0.0 {
        return Ok(None);
    }
    if spec.hill_amplitude_m == 0.0 {
        return Ok(None);
    }
    let wavelength_m = spec.hill_wavelength_m;
    if !wavelength_m.is_finite() || wavelength_m <= 0.0 {
        return Ok(None);
    }
    let Some(flight_height_m) = scene.flight_height_agl_m() else {
        return Err(SceneRunError::TerrainNeedsFlightHeight {
            hill_amplitude_m: spec.hill_amplitude_m,
            hill_wavelength_m: wavelength_m,
        });
    };
    // The one-ripple factor, kept as a reported reference: it is what the
    // `exp(-2*pi*z/L)` statement in older notes means, and it is the right
    // number for a ground with a single sinusoidal ridge.
    let slope_decay =
        blackbird_core::orographic_slope_decay(flight_height_m, wavelength_m);
    let mean_chord = 0.5 * (cfg.root_chord_m + cfg.tip_chord_m);
    // The lattice puts each station's leading edge at x = 0 and the moment
    // reference at the quarter chord, so the field is sampled there.
    let x_probe = 0.25 * mean_chord;
    let half_b = 0.5 * cfg.span_m;
    let dy = cfg.span_m / cfg.n_span as f64;
    let mut inc = Vec::with_capacity(cfg.n_span);
    let mut any = false;
    for j in 0..cfg.n_span {
        let y_mid = -half_b + (j as f64 + 0.5) * dy;
        // One authority for the model: `core::ground` also gives preflight its
        // peak and the view the number it prints, so a warning cannot describe a
        // scene the solve answers differently.
        let rad = terrain.orographic_incidence_rad(x_probe, y_mid, flight_height_m);
        if rad != 0.0 || terrain.height_at(x_probe, y_mid) != 0.0 {
            any = true;
        }
        inc.push(rad);
    }
    Ok(any.then_some(TerrainUpwash {
        station_incidence_rad: inc,
        flight_height_m,
        slope_decay,
    }))
}

/// The orographic upwash the lattice is asked to fly through.
pub struct TerrainUpwash {
    /// Incidence increment per span station, rad.
    pub station_incidence_rad: Vec<f64>,
    /// Height above ground the model flies at [m].
    pub flight_height_m: f64,
    /// `exp(-2*pi*z/L)`: the fraction of the surface slope still present aloft.
    pub slope_decay: f64,
}

/// The relative airspeed a scene's Reynolds number implies, or `None` when the
/// scene does not state enough to work it out.
///
/// `V = Re * nu / c`, with `nu` from the scene's own atmosphere and `c` the mean
/// chord of the wing in the case. This is the same relation the assembly path
/// uses to derive a propwash freestream, and it is the speed the wind is
/// measured against - a 5 m/s gust is a 9 degree incidence change at 30 m/s and
/// a 45 degree one at 5 m/s, so the number has to be real.
pub fn scene_reference_speed_m_s(scene: &CaseScene, mean_chord_m: f64) -> Option<f64> {
    let re = scene.operating_point.reynolds_number;
    // The viscosity comes from the scene's own atmosphere, not a sea-level
    // constant: at 3,000 m `nu` is 15% higher, so the same Reynolds number is a
    // 15% higher airspeed and a 5 m/s gust is 15% less incidence.
    let nu = scene.atmosphere.evaluate().ok()?.kinematic_viscosity_m2_s;
    if !re.is_finite() || re <= 0.0 || !nu.is_finite() || nu <= 0.0 {
        return None;
    }
    if !mean_chord_m.is_finite() || mean_chord_m <= 0.0 {
        return None;
    }
    let v = re * nu / mean_chord_m;
    v.is_finite().then_some(v)
}

/// What a scene's wind does to a wing, as the lattice can express it.
#[derive(Debug)]
pub struct WindEffects {
    /// Incidence increment from the vertical gust at each span station, rad.
    pub station_incidence_rad: Vec<f64>,
    /// Mean-wind head/tail component [m/s], positive along the flight direction.
    pub axial_m_s: f64,
    /// Mean-wind crosswind component [m/s], positive toward `+z`.
    pub lateral_m_s: f64,
    /// Relative airspeed `|V_flight - V_wind|` [m/s].
    pub relative_speed_m_s: f64,
    /// Sideslip the mean crosswind imposes, degrees, positive crossflow toward
    /// the lattice's `+y` semispan. This is the `beta` the VLM solves with; a
    /// value outside `VLM_SIDESLIP_BAND_DEG` is a preflight blocker
    /// (`wing_sideslip_deg_outside_band`).
    pub sideslip_deg: f64,
    /// Peak `|w|` the frozen gust field produced over the span [m/s].
    pub peak_gust_w_m_s: f64,
    /// Peak incidence increment over the span, degrees.
    pub peak_incidence_deg: f64,
    /// Airspeed the wind was measured against [m/s].
    pub airspeed_m_s: f64,
    /// Sample of the mean wind the shear law gives at the flight height [m/s].
    pub mean_at_flight_height_m_s: f64,
}

/// Turn a scene's `wind` block into the per-station incidence the lattice takes.
///
/// The model is deliberately narrow, and says so rather than pretending
/// otherwise:
///
/// - **The vertical gust is solved.** `WindField::sample` runs the seeded Dryden
///   (or von Karman) filter, and stations are walked from one tip to the other
///   advancing the field by `dy / advection`. That is Taylor's frozen-field
///   hypothesis: the turbulence the far tip sees is what the near tip saw
///   `dy / U` seconds earlier. Each sample's vertical component `w` becomes an
///   incidence increment `atan(w / V)`, which is what a gust physically does to
///   the local flow angle.
/// - **The mean wind is split into its parts.** A steady horizontal wind shifts
///   the relative velocity vector. Its axial component changes the airspeed,
///   which leaves the dimensionless coefficients unchanged and scales the
///   forces; its lateral component is a sideslip `beta = atan2(lateral,
///   airspeed + axial)`, which the lattice solves in its boundary condition,
///   Kutta-Joukowski force and Trefftz-plane projection (its stated limits live
///   on [`crate::vlm::VLM_SIDESLIP_BAND_DEG`]). The sideslip is measured against
///   the forward component of the relative flow, not the total relative speed,
///   so it is the angle the wing actually meets the air at. A steady mean wind
///   still does not change the *pitch* incidence; only the vertical gust does.
///
/// `Ok(None)` for a scene with no wind block, so a case that never mentioned
/// wind takes the exact same code path and lands on the same bits.
///
/// **Every other failure is an error.** This used to return `Option` and turn
/// each `WindField::new` / `WindField::sample` failure into `None` with `?`,
/// which meant a diverged filter produced the still-air coefficients under a
/// scene that stated weather: the same silent-substitution fault the rest of
/// this file was cleaned of. Preflight blocks a bad wind today, so the fault
/// was latent, and latent is exactly the state the next bypass restores.
fn wind_effects(
    scene: &CaseScene,
    cfg: &VlmWingConfig,
) -> Result<Option<WindEffects>, SceneRunError> {
    let Some(spec) = scene.wind.as_ref() else {
        return Ok(None);
    };
    let mean_chord = 0.5 * (cfg.root_chord_m + cfg.tip_chord_m);
    let airspeed = scene_reference_speed_m_s(scene, mean_chord).ok_or_else(|| {
        SceneRunError::Wind(format!(
            "the scene Reynolds number {} and mean chord {mean_chord} m do not give a \
             finite airspeed through the scene atmosphere",
            scene.operating_point.reynolds_number
        ))
    })?;
    // A wind whose own numbers do not build a field is a preflight blocker
    // (`bad_wind`). Reaching here with a bad one means the caller skipped
    // preflight, and the honest answer is that the wind was not applied -- an
    // error, not a quiet still-air run.
    let wind_cfg = spec.to_wind_config(airspeed).map_err(|e| {
        SceneRunError::Wind(format!("wind config at airspeed {airspeed:.3} m/s: {e}"))
    })?;
    let mean_at_height = wind_cfg.mean_speed_at(spec.flight_height_m);
    let mut field = WindField::new(wind_cfg).map_err(|e| {
        SceneRunError::Wind(format!(
            "building the wind field for flight height {} m: {e}",
            spec.flight_height_m
        ))
    })?;

    let half_b = 0.5 * cfg.span_m;
    let dy = cfg.span_m / cfg.n_span as f64;
    let advection = spec.advection_m_s.unwrap_or(airspeed);
    // One step per station spacing: the frozen field advances by the time the
    // air takes to travel one station.
    let dt = if advection > 0.0 { dy / advection } else { 0.0 };
    let mut inc = Vec::with_capacity(cfg.n_span);
    let mut peak_w: f64 = 0.0;
    let mut peak_inc: f64 = 0.0;
    for station in 0..cfg.n_span {
        let sample = field.sample(spec.flight_height_m, dt).map_err(|e| {
            SceneRunError::Wind(format!(
                "sampling the gust at flight height {} m, station {station} of {}: {e}",
                spec.flight_height_m, cfg.n_span
            ))
        })?;
        let w = sample[2];
        if !w.is_finite() {
            return Err(SceneRunError::Wind(format!(
                "the gust filter returned a non-finite vertical component {w} at flight \
                 height {} m, station {station} of {}; the lattice would read that as a NaN \
                 incidence",
                spec.flight_height_m, cfg.n_span
            )));
        }
        let delta = (w / airspeed).atan();
        peak_w = peak_w.max(w.abs());
        peak_inc = peak_inc.max(delta.abs());
        inc.push(delta);
    }
    // Silence the unused-`half_b` warning without dropping the derivation: the
    // stations run from `-b/2` to `+b/2` and `dy` is the spacing, so the span
    // is exactly covered.
    debug_assert!((half_b / dy - 0.5 * cfg.n_span as f64).abs() < 1e-9);

    // Mean wind in the earth frame. `direction_deg` is where the wind comes
    // from, clockwise from `+x`, so the velocity vector points the opposite way.
    let theta = spec.direction_deg.to_radians();
    let speed_at_height = mean_at_height;
    let w_x = -speed_at_height * theta.cos();
    let w_z = -speed_at_height * theta.sin();
    let axial = w_x; // flight is along +x
    let lateral = w_z;
    let forward = airspeed + axial;
    let relative = (forward.powi(2) + lateral.powi(2)).sqrt();
    // Sideslip is the angle between the relative flow and the flight direction:
    // `atan2(lateral, forward)`, not `atan(lateral / relative)` (which
    // understates it and has no answer when the forward component is zero or
    // negative). `atan2` returns the full angle, so a tailwind stronger than
    // the airspeed lands outside the lattice band and is refused by preflight
    // instead of being folded in as a small angle.
    let sideslip = if relative > 0.0 {
        lateral.atan2(forward).to_degrees()
    } else {
        0.0
    };

    Ok(Some(WindEffects {
        station_incidence_rad: inc,
        axial_m_s: axial,
        lateral_m_s: lateral,
        relative_speed_m_s: relative,
        sideslip_deg: sideslip,
        peak_gust_w_m_s: peak_w,
        peak_incidence_deg: peak_inc.to_degrees(),
        airspeed_m_s: airspeed,
        mean_at_flight_height_m_s: speed_at_height,
    }))
}

/// Add two per-station incidence lists, refusing the pair that cannot be added.
///
/// Terrain gives an orographic upwash and wind gives a gust, and a wing over a
/// hill in gusty air sees both. They are sums of angles, which is only right
/// while both are small enough that `sin(a + b)` is `sin(a) + sin(b)` to the
/// accuracy of the lattice; `VLM_GUST_MAX_AMPLITUDE_DEG`'s published band is the
/// limit that already applies to either term alone.
fn sum_station_incidence(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    if a.len() != b.len() {
        return None;
    }
    Some(a.iter().zip(b.iter()).map(|(x, y)| x + y).collect())
}

pub fn load_airfoil(
    source: &AirfoilSource,
    project_root: &Path,
) -> Result<Airfoil, SceneRunError> {
    match source {
        AirfoilSource::Naca4 { code } => {
            Airfoil::naca4(code, 65).map_err(|e| SceneRunError::Airfoil(e.to_string()))
        }
        AirfoilSource::UiucDat { path } => {
            let full = if Path::new(path).is_absolute() {
                Path::new(path).to_path_buf()
            } else {
                project_root.join(path)
            };
            let raw = std::fs::read_to_string(&full).map_err(|source| SceneRunError::ReadDat {
                path: full.display().to_string(),
                source,
            })?;
            Airfoil::from_uiuc_dat(&raw).map_err(|e| SceneRunError::Airfoil(e.to_string()))
        }
    }
}

/// Builds a receipt in the one shared shape. Adapters pass their own
/// `run_id` and `host_gpu` labels.
///
/// Hashing the results is fallible on purpose: `serde_json::to_vec` only fails
/// for a non-string map key or a non-finite float, and `unwrap_or_default()`
/// used to record the SHA-256 of *empty bytes* as `results_hash`. Two different
/// runs would then compare equal, which defeats the determinism check.
pub fn build_receipt(
    scene: &CaseScene,
    scene_hash: &str,
    run_id: String,
    host_gpu: String,
    results: &Value,
    headline: HeadlineCoefficients,
) -> Result<RunReceipt, SceneRunError> {
    build_receipt_with_extensions(
        scene,
        scene_hash,
        run_id,
        host_gpu,
        results,
        headline,
        Vec::new(),
    )
}

/// [`build_receipt`], plus the extensions that touched the run.
///
/// An empty `extensions` produces a receipt byte-identical to
/// [`build_receipt`]: [`RunReceipt::extensions_applied`] is skipped when
/// empty, so an unmodded run's stored bytes and SHA-256 do not move.
/// A non-empty list that contains an `override` or a `wrap` adds one
/// `MODDED` line per such capability to `gate_note.gates_skipped` — an
/// edited run is not the run the core gates measured, and the receipt has
/// to say so where a reader already looks for skipped gates.
#[allow(clippy::too_many_arguments)]
pub fn build_receipt_with_extensions(
    scene: &CaseScene,
    scene_hash: &str,
    run_id: String,
    host_gpu: String,
    results: &Value,
    headline: HeadlineCoefficients,
    extensions: Vec<blackbird_core::AppliedExtension>,
) -> Result<RunReceipt, SceneRunError> {
    let bytes = serde_json::to_vec(results)
        .map_err(|e| SceneRunError::Serialize(format!("results could not be hashed: {e}")))?;
    let results_hash = sha256_hex(&bytes);
    let mut gate_note = gate_note_for(scene, results);
    for ext in &extensions {
        for cap in ext.capabilities.iter().filter(|c| c.mode.is_edit()) {
            gate_note.gates_skipped.push(cap.gate_note_line(&ext.id));
        }
    }
    Ok(RunReceipt {
        run_id,
        scene_hash: scene_hash.to_string(),
        solver: scene.solver.label(),
        solver_version: env!("CARGO_PKG_VERSION").to_string(),
        seed: scene.seed,
        host_gpu,
        status: "completed".to_string(),
        results_hash,
        headline_coefficients: headline,
        gate_note: Some(gate_note),
        extensions_applied: extensions,
        worker: None,
    })
}

/// Published Ladson NACA 0012 drag the airfoil RANS case is measured against.
const LADSON_CD_REFERENCE: f64 = 0.00809;

/// The gate bookkeeping for a receipt (S7): what was measured, on what mesh,
/// and what did not pass. A stored result can then be told apart from a
/// validated one without re-reading the results blob.
fn gate_note_for(scene: &CaseScene, results: &Value) -> blackbird_core::GateNote {
    let mut gates_run = Vec::new();
    let mut gates_skipped = Vec::new();
    let mut reference = "none".to_string();
    let mesh_cells = results
        .get("rans")
        .and_then(|r| r.get("cell_count"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    match &scene.solver {
        SolverChoice::Rans { rans } => {
            gates_run.push("S2 force and moment integrated from the wall faces".to_string());
            gates_run.push("S6 legacy VTK written".to_string());
            if matches!(rans.geometry, blackbird_core::RansGeometry::Airfoil) {
                reference = format!("Ladson NACA 0012 Re 6e6 Cd {LADSON_CD_REFERENCE}");
                let cd = results
                    .get("rans")
                    .and_then(|r| r.get("cd"))
                    .and_then(|v| v.as_f64());
                match cd {
                    Some(cd) => {
                        let counts = (cd - LADSON_CD_REFERENCE) * 10_000.0;
                        if counts.abs() <= 5.0 {
                            gates_run.push(format!(
                                "S2 drag vs Ladson within 5 counts ({counts:+.1})"
                            ));
                        } else {
                            gates_skipped.push(format!(
                                "S2 drag vs Ladson: NOT met ({counts:+.1} counts on {} cells),                                  band not widened",
                                mesh_cells.unwrap_or(0)
                            ));
                        }
                    }
                    None => gates_skipped
                        .push("S2 drag vs Ladson: no cd in the result".to_string()),
                }
            } else {
                gates_skipped.push(
                    "S2 drag vs published data: no reference case for this geometry".to_string(),
                );
            }
        }
        SolverChoice::Panel2d => {
            gates_run.push("2D panel lift and drag against the stored polar".to_string());
        }
        SolverChoice::Vlm { .. } => {
            gates_run.push("VLM lift and induced drag; attached-flow band reported".to_string());
            gates_skipped.push("3D wing lift/drag vs wind tunnel: not measured".to_string());
        }
        SolverChoice::Cht { .. } => {
            gates_run.push(
                "CHT solid conduction + convective interface solve completed".to_string(),
            );
            reference =
                "analytic series thermal resistance (wall conduction + convection)".to_string();
            let numeric = results
                .get("cht")
                .and_then(|r| r.get("t_interface_k"))
                .and_then(|v| v.as_f64());
            let analytic = results
                .get("cht")
                .and_then(|r| r.get("analytic_t_interface_k"))
                .and_then(|v| v.as_f64());
            match (numeric, analytic) {
                (Some(t), Some(a)) if t.is_finite() && a.is_finite() && a != 0.0 => {
                    let rel = (t - a).abs() / a.abs();
                    if rel < 1e-6 {
                        gates_run.push(format!(
                            "CHT interface temperature vs analytic series resistance within 1e-6 relative ({rel:.2e})"
                        ));
                    } else {
                        gates_skipped.push(format!(
                            "CHT interface temperature vs analytic series resistance: NOT met ({rel:.2e} relative)"
                        ));
                    }
                }
                _ => gates_skipped.push(
                    "CHT interface temperature vs analytic series resistance: no \
                     numeric/analytic pair in the result"
                        .to_string(),
                ),
            }
        }
        SolverChoice::Structures { .. } => {
            gates_run.push(
                "structural FEA solve completed (mesh, material, BCs and loads preflighted)"
                    .to_string(),
            );
            reference = "the structural receipt's own case (displacement and stress)"
                .to_string();
            gates_skipped.push(
                "structural benchmark vs closed-form reference: not checked on the shared path; \
                 the standalone cases/structures_cantilever gate pins the comparison"
                    .to_string(),
            );
        }
        other => {
            gates_run.push(format!("{} solve completed", other.name()));
        }
    }

    blackbird_core::GateNote {
        mesh_cells,
        gates_run,
        gates_skipped,
        reference,
    }
}

/// Ephemeral progress event emitted during `run_scene_with_events`.
/// Never hashed into receipts or scene hashes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ProgressEvent {
    TierChosen {
        solver: String,
        tier: String,
    },
    IterationResidual {
        solver: String,
        iteration: usize,
        residual: f64,
    },
    RunningCoefficients {
        solver: String,
        cl: f64,
        cd: f64,
        cm: f64,
    },
    Done {
        solver: String,
        residual: f64,
    },
}

/// Runs one scene through its selected CPU solver.
///
/// `project_root` resolves relative UIUC `.dat` paths.
/// The returned results JSON always has `scene_hash`, `solver`,
/// `atmosphere`, and one native result key. Panel scenes also keep the
/// `panel_2d` and `neuralfoil` keys.
pub fn run_scene(
    scene: &CaseScene,
    project_root: &Path,
) -> Result<SceneRunOutput, SceneRunError> {
    run_scene_inner(
        scene,
        project_root,
        &blackbird_core::CancelToken::never(),
        |_| {},
        None,
    )
}

/// [`run_scene_cancellable`], with a loaded extension host.
///
/// This is the one entry point that can answer a `SolverChoice::Extension`
/// scene and the one that records `extensions_applied` in the receipt. A
/// host that reports no edits and resolves no interception produces exactly
/// the run [`run_scene`] produces — the direct path is not a second copy of
/// the solvers, it is the same code with nothing to ask.
pub fn run_scene_with_host(
    scene: &CaseScene,
    project_root: &Path,
    cancel: &blackbird_core::CancelToken,
    host: &mut dyn SceneExtensionHost,
    sink: impl FnMut(ProgressEvent),
) -> Result<SceneRunOutput, SceneRunError> {
    run_scene_inner(scene, project_root, cancel, sink, Some(host))
}

/// [`run_scene`] with cooperative cancellation. The token is polled
/// inside the long solvers (RANS SIMPLE loops, CPU LBM step loop) and
/// checked before dispatch and before the receipt is built, so a cancel
/// that lands during a short direct solve discards its result rather
/// than reporting it. CLI and other non-cancelling callers keep using
/// [`run_scene`], which passes a never-cancelled token.
pub fn run_scene_cancellable(
    scene: &CaseScene,
    project_root: &Path,
    cancel: &blackbird_core::CancelToken,
) -> Result<SceneRunOutput, SceneRunError> {
    run_scene_inner(scene, project_root, cancel, |_| {}, None)
}

/// Runs one scene through its selected CPU solver, streaming ephemeral `ProgressEvent`s
/// to `sink` without altering receipts, results, or hashes.
pub fn run_scene_with_events<F>(
    scene: &CaseScene,
    project_root: &Path,
    sink: F,
) -> Result<SceneRunOutput, SceneRunError>
where
    F: FnMut(ProgressEvent),
{
    run_scene_inner(
        scene,
        project_root,
        &blackbird_core::CancelToken::never(),
        sink,
        None,
    )
}

/// Results-level honesty notes for declared input the solver did not
/// consume (adversarial cycles 4-5). Preflight warns about the same
/// facts at `scene validate`, but a results file is what gets read
/// beside the coefficients, and preflight warnings never reached it:
/// a VLM run over a full trainer assembly returned wing-only
/// coefficients with no note that the fuselage, nacelles, and engines
/// were unmodelled, and an unknown material assignment aero-ran clean
/// because no scene solver consumes materials. The notes name every
/// unmodelled component / unconsumed material; scenes without an
/// assembly or materials get no new keys, so their results (and
/// results hashes) are unchanged.
fn add_unconsumed_input_notes(scene: &CaseScene, results: &mut Value) {
    if let Some(aircraft) = &scene.aircraft {
        let kind_name = |kind: ComponentKind| match kind {
            ComponentKind::Wing => "wing",
            ComponentKind::Fuselage => "fuselage",
            ComponentKind::Nacelle => "nacelle",
            ComponentKind::Engine => "engine",
        };
        match &scene.solver {
            SolverChoice::Vlm { .. } | SolverChoice::Propwash { .. } => {
                let propwash = matches!(scene.solver, SolverChoice::Propwash { .. });
                let mut wing_seen = false;
                let mut engine_seen = false;
                let mut modelled: Vec<Value> = Vec::new();
                let mut unmodelled: Vec<Value> = Vec::new();
                for component in &aircraft.components {
                    let is_modelled = match &component.params {
                        ComponentParams::Wing { .. } if !wing_seen => {
                            wing_seen = true;
                            true
                        }
                        ComponentParams::Engine {
                            engine_kind: EngineKind::Propeller,
                            ..
                        } if propwash && !engine_seen => {
                            engine_seen = true;
                            true
                        }
                        _ => false,
                    };
                    let entry = json!({
                        "name": component.name,
                        "kind": kind_name(component.kind),
                    });
                    if is_modelled {
                        modelled.push(entry);
                    } else {
                        unmodelled.push(entry);
                    }
                }
                if !unmodelled.is_empty() {
                    results["aircraft_not_modelled"] = json!({
                        "aircraft": aircraft.name,
                        "modelled_components": modelled,
                        "unmodelled_components": unmodelled,
                        "note": format!(
                            "solver '{}' models {} only; the unmodelled components do not \
                             change the coefficients. Fuselage/nacelle/engine interference \
                             and jet thrust are not in this solve, so the coefficients are \
                             not the whole aircraft's",
                            scene.solver.name(),
                            if propwash {
                                "the first wing and the first propeller engine's slipstream"
                            } else {
                                "the first wing component"
                            }
                        ),
                    });
                }
            }
            _ => {
                results["aircraft_not_consumed"] = json!({
                    "aircraft": aircraft.name,
                    "components": aircraft.components.iter().map(|c| json!({
                        "name": c.name,
                        "kind": kind_name(c.kind),
                    })).collect::<Vec<_>>(),
                    "note": format!(
                        "solver '{}' does not read the aircraft assembly: this is the \
                         no-aircraft answer. The solvers that consume an assembly are \
                         vlm (first wing) and propwash (first wing + first propeller \
                         engine)",
                        scene.solver.name()
                    ),
                });
            }
        }
    }
    let assignments: Vec<Value> = scene
        .material_assignments
        .iter()
        .map(|a| json!({"selection": a.selection, "material": a.material}))
        .collect();
    let component_materials: Vec<Value> = scene
        .aircraft
        .as_ref()
        .map(|aircraft| {
            aircraft
                .components
                .iter()
                .filter_map(|c| {
                    c.material
                        .as_ref()
                        .map(|m| json!({"component": c.name, "material": m}))
                })
                .collect()
        })
        .unwrap_or_default();
    if !assignments.is_empty() || !component_materials.is_empty() {
        results["materials_not_consumed"] = json!({
            "material_assignments": assignments,
            "component_materials": component_materials,
            "note": format!(
                "solver '{}' does not consume materials: they do not change the result \
                 and their names were not checked against the materials library by \
                 this run. Materials are consumed by `aircraft build` (mass \
                 reporting), which is where an unknown material name fails",
                scene.solver.name()
            ),
        });
    }
    // Adversarial cycle 8: preflight warned `wind_not_consumed` /
    // `terrain_not_consumed` at validate, but the results file — the
    // thing read beside the coefficients — carried no such note, and
    // a mesh spec / named selections were silent at both stages. A
    // rigid run over a scene stating wind, hills, a mesh spec and
    // selections returned still-air flat-ground numbers whose results
    // named only the unconsumed aircraft and materials. Mirror the
    // preflight verdicts here; scenes without these inputs get no new
    // keys, so their hashes are unchanged.
    if scene.wind.is_some() && !matches!(scene.solver, SolverChoice::Vlm { .. }) {
        results["wind_not_consumed"] = json!({
            "note": format!(
                "solver '{}' does not read the stated wind: this is the still-air \
                 answer. The solver that consumes wind is vlm (frozen gust as a \
                 per-station incidence)",
                scene.solver.name()
            ),
        });
    }
    if let Some(terrain) = &scene.terrain {
        if terrain.hill_amplitude_m.abs() > 0.0 {
            if matches!(scene.solver, SolverChoice::Vlm { .. }) {
                results["terrain_partially_consumed"] = json!({
                    "hill_amplitude_m": terrain.hill_amplitude_m,
                    "note": "solver 'vlm' reads the terrain slope as a per-station \
                             upwash decayed with flight height; the ground surface \
                             itself is not solved and the flow near it is not computed",
                });
            } else {
                results["terrain_not_consumed"] = json!({
                    "hill_amplitude_m": terrain.hill_amplitude_m,
                    "note": format!(
                        "solver '{}' does not read the stated terrain: this is the \
                         flat-ground answer. The solver that consumes terrain is \
                         vlm (orographic upwash from the slope at each span station)",
                        scene.solver.name()
                    ),
                });
            }
        }
    }
    if let Some(mesh) = &scene.mesh {
        results["mesh_not_consumed"] = json!({
            "physical_groups": mesh.physical_groups.iter().map(|g| json!({
                "name": g.name,
                "dimension": g.dimension,
            })).collect::<Vec<_>>(),
            "note": format!(
                "solver '{}' does not read the mesh spec: it does not change the \
                 result. The mesh spec is consumed by `mesh generate`, not by a \
                 scene solver",
                scene.solver.name()
            ),
        });
    }
    if !scene.named_selections.is_empty() {
        results["selections_not_consumed"] = json!({
            "selections": scene.named_selections.iter()
                .map(|sel| sel.name.clone()).collect::<Vec<_>>(),
            "note": format!(
                "solver '{}' does not read named selections: they do not change \
                 the result. Selections are resolved by `selection list` and \
                 referenced by material assignments",
                scene.solver.name()
            ),
        });
    }
}

fn run_scene_inner<F>(
    scene: &CaseScene,
    project_root: &Path,
    cancel: &blackbird_core::CancelToken,
    mut sink: F,
    mut host: Option<&mut dyn SceneExtensionHost>,
) -> Result<SceneRunOutput, SceneRunError>
where
    F: FnMut(ProgressEvent),
{
    if cancel.is_cancelled() {
        return Err(SceneRunError::Cancelled(
            "cancelled before the solve started".to_string(),
        ));
    }
    // `preflight_scene` is core preflight unchanged for every solver except
    // `structures`, where it appends the structural preflight (the payload
    // is opaque to core). Same agreement rule: the first blocker stops the
    // run with its code and message.
    let report = crate::structures::preflight_scene(scene, project_root);
    if !report.ok {
        let first = report
            .blockers
            .first()
            .expect("a failed preflight report must contain at least one blocker");
        return Err(SceneRunError::Preflight {
            code: first.code.clone(),
            message: first.message.clone(),
        });
    }

    let scene_hash = scene
        .canonical_hash()
        .map_err(|e| SceneRunError::SceneHash(e.to_string()))?;
    let atmo = scene
        .atmosphere
        .evaluate()
        .map_err(|e| SceneRunError::Atmosphere(e.to_string()))?;

    let base = |solver: &SolverChoice| {
        json!({
            "scene_hash": scene_hash,
            "solver": solver.name(),
            "atmosphere": atmo,
        })
    };

    sink(ProgressEvent::TierChosen {
        solver: scene.solver.name().to_string(),
        tier: "cpu".to_string(),
    });

    // Who answers this solve? A scene may name an extension, and a loaded
    // extension may override a first-party solver's address. The host owns
    // both answers (manifests live there); this crate only asks. With no
    // host, or a host that resolves nothing, `extension_answer` is `None` and
    // the built-in match below runs exactly as it did before.
    let intercept = match host.as_deref() {
        None => None,
        Some(h) => h
            .intercept_for(&scene.solver)
            .map_err(|reason| SceneRunError::ExtensionRefused {
                address: extension_request_label(&scene.solver),
                reason,
            })?,
    };
    let extension_answer = match &intercept {
        None => None,
        Some(address) => {
            let Some(h) = host.as_deref_mut() else {
                // Unreachable: `intercept` is only `Some` when a host
                // resolved it. Refuse rather than solve the wrong solver.
                return Err(SceneRunError::ExtensionNotHosted {
                    address: address.clone(),
                });
            };
            if cancel.is_cancelled() {
                return Err(SceneRunError::Cancelled(format!(
                    "cancelled before `{address}` was called"
                )));
            }
            // A solver extension receives the whole scene, not a paraphrase
            // of it: the receipt's hash is over that scene, and a mod that
            // read a reduced payload would be answering a different case.
            let args = serde_json::to_vec(&json!({
                "address": address,
                "solver": scene.solver.label(),
                "scene": scene,
                "params": extension_params(&scene.solver),
            }))
            .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            let answer = h.answer(address, &args, cancel).map_err(|reason| {
                SceneRunError::ExtensionRefused {
                    address: address.clone(),
                    reason,
                }
            })?;
            if cancel.is_cancelled() {
                return Err(SceneRunError::Cancelled(format!(
                    "`{address}` answered after cancellation was requested; its result is \
                     discarded"
                )));
            }
            Some(parse_solver_answer(address, &answer)?)
        }
    };

    let (mut results, headline, residual) = if let Some(answer) = extension_answer {
        // The mod's own numbers, namespaced under one key so a mod cannot
        // overwrite `scene_hash`, `solver`, or a first-party result block.
        let mut r = base(&scene.solver);
        r["extension_solver"] = json!({
            "address": intercept,
            "requested": extension_request_label(&scene.solver),
            "cl": answer.cl,
            "cd": answer.cd,
            "cm": answer.cm,
            "attached_flow": answer.attached_flow,
            "note": answer.note,
            "data": answer.data,
        });
        (r, answer.headline(), answer.residual)
    } else {
        // Which sub-solver hook slots a loaded extension answers, resolved once
        // for this run. A hook call has to re-enter the host (`answer` is
        // `&mut`), so the borrowing order is fixed: ask "who answers this slot?"
        // with a shared borrow here, then put a `RefCell` around a reborrow of
        // the host. Nothing answering = every hook is `None` = the exact
        // unmodded solve, down to the receipt bytes.
        let hook_addresses: HookAddresses = match host.as_deref() {
            Some(h) => {
                resolve_hook_addresses(h).map_err(|reason| SceneRunError::ExtensionRefused {
                    address: "solver_closure".to_string(),
                    reason,
                })?
            }
            None => Default::default(),
        };
        let bridge = host.as_deref_mut().map(RefCell::new);
        let hooks = HostHooks::new(bridge.as_ref(), cancel, &hook_addresses);
        let panel_hooks = Panel2dHooks {
            ibl_transition: hooks.has(HookId::IblTransition).then_some(&hooks as &dyn IblTransitionHook),
            post_stall: hooks.has(HookId::PostStall).then_some(&hooks as &dyn PostStallHook),
        };
        let vlm_hooks = VlmHooks {
            station_incidence: hooks
                .has(HookId::StationIncidence)
                .then_some(&hooks as &dyn StationIncidenceHook),
        };
        let propulsion_hooks = PropulsionHooks {
            wake_velocity: hooks
                .has(HookId::WakeVelocity)
                .then_some(&hooks as &dyn WakeVelocityHook),
        };
        let rans_hooks = RansHooks {
            turbulence_closure: hooks
                .has(HookId::TurbulenceClosure)
                .then_some(&hooks as &dyn TurbulenceClosureHook),
            wall_law: hooks.has(HookId::WallLaw).then_some(&hooks as &dyn WallLawHook),
        };

        match &scene.solver {
        SolverChoice::Panel2d => {
            let source = scene
                .airfoil
                .as_ref()
                .expect("preflight guarantees an airfoil");
            let foil = load_airfoil(source, project_root)?;
            let cfg = Panel2dConfig {
                reynolds: scene.operating_point.reynolds_number,
                mach: scene.operating_point.mach,
                n_crit: scene.operating_point.n_crit,
                ..Default::default()
            };
            let panel =
                solve_airfoil_2d_with_hooks(&foil, scene.operating_point.angle_of_attack_deg, &cfg, &panel_hooks)
                    .map_err(|e| SceneRunError::Panel(e.to_string()))?;
            let nf = NeuralFoilSurrogate::default().predict_and_cross_check(
                &foil,
                scene.operating_point.angle_of_attack_deg,
                cfg.reynolds,
                cfg.mach,
                panel.cl,
                panel.cd,
            );
            let headline = HeadlineCoefficients {
                cl: panel.cl,
                cd: panel.cd,
                cm: panel.cm_quarter_chord,
                attached_flow: panel.attached_flow,
            };
            let mut r = base(&scene.solver);
            r["panel_2d"] = serde_json::to_value(&panel)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["neuralfoil"] = serde_json::to_value(&nf)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            (r, headline, 0.0)
        }
        SolverChoice::Vlm { wing } => {
            // Precedence: an aircraft assembly wins over the inline
            // wing config; the inline config is the fallback when
            // there is no aircraft. (Preflight already blocks a
            // vlm scene whose aircraft has no wing.)
            let cfg = match &scene.aircraft {
                Some(assembly) => aircraft_to_vlm_config(
                    assembly,
                    scene.operating_point.angle_of_attack_deg,
                    scene.operating_point.mach,
                )
                .map_err(|e| SceneRunError::Aircraft(e.to_string()))?,
                None => to_vlm_config(wing, scene),
            };
            // A wing over hills flies through air the ground has already bent.
            // The slope of the terrain in the flight direction at each span
            // station is the orographic upwash that station sees, so it enters
            // the lattice as a per-station incidence rather than as a single
            // number for the whole wing. Flat ground gives every station exactly
            // zero and the solve is the no-terrain solve.
            let terrain_incidence = terrain_station_incidence(scene, &cfg)?;
            // Gusty air rolls the wing: the wind block's frozen turbulence is a
            // vertical velocity at each span station, which is an incidence
            // increment. Terrain upwash and a gust are both angles at the same
            // station, so they add.
            let wind = wind_effects(scene, &cfg)?;
            let station_incidence = match (&terrain_incidence, wind.as_ref()) {
                (Some(t), Some(w)) => {
                    sum_station_incidence(&t.station_incidence_rad, &w.station_incidence_rad)
                }
                (Some(t), None) => Some(t.station_incidence_rad.clone()),
                (None, Some(w)) if w.peak_incidence_deg > 0.0 => {
                    Some(w.station_incidence_rad.clone())
                }
                _ => None,
            };
            // A planform with sweep or dihedral is a different induced-flow
            // problem, so it is solved on the station lattice rather than on the
            // flat sheet. An unswept flat wing keeps the original path exactly.
            // The numbers come from whichever source built `cfg`: an assembly
            // wins over the inline wing, so its angles must win too.
            let planform = match &scene.aircraft {
                Some(assembly) => aircraft_wing_stations(assembly),
                None => wing_planform_stations(wing),
            };
            let (reported_sweep, reported_dihedral) =
                reported_wing_angles(scene, (wing.sweep_deg, wing.dihedral_deg))?;
            // The crosswind's sideslip is solved by the lattice. With no
            // sideslip (`beta == 0.0`) the solver takes its exact no-sideslip
            // path, so a wind-free scene and a head/tail-wind scene keep their
            // bit-identical arithmetic and JSON shape.
            let beta_deg = wind.as_ref().map(|w| w.sideslip_deg).unwrap_or(0.0);
            let res = solve_vlm_wing_with_options(
                &cfg,
                planform.as_deref(),
                station_incidence.as_deref(),
                beta_deg,
                &vlm_hooks,
            )
            .map_err(|e| SceneRunError::Vlm(e.to_string()))?;
            // The total angle each station is asked to fly at. `res.cl` is the
            // correct solution of the linear lattice either way; this number
            // decides whether that solution describes a wing. With sideslip the
            // flow leaves the chord plane, so the angle the wing meets the air
            // at is the cone angle `acos(cos(alpha_local) * cos(beta))`; at
            // zero sideslip it reduces exactly to `|alpha_local|`.
            let alpha_deg = scene.operating_point.angle_of_attack_deg;
            let cos_beta = beta_deg.to_radians().cos();
            let total_angle_deg = |alpha_local_deg: f64| -> f64 {
                if beta_deg == 0.0 {
                    alpha_local_deg.abs()
                } else {
                    (alpha_local_deg.to_radians().cos() * cos_beta)
                        .clamp(-1.0, 1.0)
                        .acos()
                        .to_degrees()
                }
            };
            let peak_total_deg = station_incidence
                .as_ref()
                .map(|inc| {
                    inc.iter().fold(0.0_f64, |m, v| {
                        m.max(total_angle_deg(alpha_deg + v.to_degrees()))
                    })
                })
                .unwrap_or_else(|| total_angle_deg(alpha_deg));
            let attached_flow = peak_total_deg <= crate::vlm::VLM_ATTACHED_FLOW_BAND_DEG;
            let headline = HeadlineCoefficients {
                cl: res.cl,
                cd: res.cdi,
                cm: res.cm_le,
                attached_flow,
            };
            let mut r = base(&scene.solver);
            r["vlm"] = serde_json::to_value(&res)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            // Say which geometry was integrated. A swept case and an unswept one
            // differ by more than a label, and a reader comparing two runs needs
            // to see which lattice produced the number.
            let mut incidence_block = json!({
                "alpha_deg": alpha_deg,
                "peak_total_deg": peak_total_deg,
                "attached_flow_band_deg": crate::vlm::VLM_ATTACHED_FLOW_BAND_DEG,
                "past_band": !attached_flow,
                "note": if attached_flow {
                    "every station flies inside the band where an attached-flow lattice                      describes a wing"
                } else {
                    "at least one station is past the attached-flow band: the lattice still                      returns the linear solution, but it is not the lift of an attached                      wing there, and the headline's attached_flow is false for that reason"
                },
            });
            // Additive only when a sideslip is actually solved, so a no-wind
            // result keeps its exact bytes.
            if beta_deg != 0.0 {
                incidence_block["sideslip_deg"] = json!(beta_deg);
            }
            r["incidence"] = incidence_block;
            r["planform"] = json!({
                "sweep_deg": reported_sweep,
                "dihedral_deg": reported_dihedral,
                "consumed_by": if planform.is_some() { "vlm station lattice" } else { "vlm flat sheet" },
                "model": "leading edge placed per station: x_le = |y|*tan(sweep), \
                          z_le = |y|*tan(dihedral); lift integrated along the span, \
                          induced downwash in a straight-aft Trefftz plane",
                "limits": "lift is projected onto the span and stays vertical; a real \
                          dihedral also turns lift sideways and couples the semispans, \
                          which this lattice does not model",
            });
            if let Some(w) = &wind {
                // Say exactly which part of the wind reached the lattice and
                // which part did not. The vertical gust and the mean crosswind's
                // sideslip are solved; the wake skew and sideforce sideslip
                // would bring are not, and saying so is part of the result.
                let deg: Vec<f64> = w.station_incidence_rad.iter().map(|v| v.to_degrees()).collect();
                r["wind"] = json!({
                    "consumed_by": "vlm",
                    "model": "frozen vertical gust per span station: atan(w / V), sampled \
                              from the seeded Dryden field, stations walked at dy / advection \
                              (Taylor's frozen-field hypothesis), so the span sees the field's \
                              streamwise sequence over the time it takes to fly one span, not a \
                              simultaneous 3-D z-slice; terrain upwash adds to it. The mean \
                              wind's lateral component is sideslip beta = atan2(lateral, \
                              airspeed + axial), solved by the lattice in its boundary \
                              condition (normal wash -sin(alpha)*cos(beta)), its \
                              Kutta-Joukowski force (cos(beta)*dy - sin(beta)*dx) and its \
                              Trefftz-plane projection (cos(beta)*dy spacing)",
                    "airspeed_m_s": w.airspeed_m_s,
                    "mean_at_flight_height_m_s": w.mean_at_flight_height_m_s,
                    "axial_m_s": w.axial_m_s,
                    "lateral_m_s": w.lateral_m_s,
                    "relative_speed_m_s": w.relative_speed_m_s,
                    "peak_gust_w_m_s": w.peak_gust_w_m_s,
                    "peak_incidence_deg": w.peak_incidence_deg,
                    "station_incidence_deg": deg,
                    "sideslip_deg": w.sideslip_deg,
                    "sideslip_band_deg": [
                        crate::vlm::VLM_SIDESLIP_BAND_DEG.0,
                        crate::vlm::VLM_SIDESLIP_BAND_DEG.1
                    ],
                    "not_modelled": "wake skew: the trailing legs stay parallel to the chord \
                                     direction instead of rotating with the wake, so the \
                                     sideslip redistribution of downwash and the sideforce \
                                     coefficient are not modelled; flat panels also have no \
                                     lateral crossflow drag or dihedral crossflow coupling. \
                                     The mean wind's axial component leaves the dimensionless \
                                     coefficients unchanged and only scales the forces, the \
                                     vertical variation of the mean wind across the span is \
                                     not modelled, and gusts reach only the vlm solver",
                });
            }
            if let Some(terrain_upwash) = &terrain_incidence {
                let deg: Vec<f64> = terrain_upwash
                    .station_incidence_rad
                    .iter()
                    .map(|v| v.to_degrees())
                    .collect();
                let peak = deg.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                r["terrain"] = json!({
                    "consumed_by": "vlm",
                    "model": "orographic upwash: the boundary slope of this ground convolved \
                              with the half-space Poisson kernel, z / (2 pi (u^2 + v^2 + z^2)^(3/2)), \
                              whose transform is exp(-|k| z) per Fourier component; evaluated \
                              at each span station at the quarter chord",
                    "flight_height_m": terrain_upwash.flight_height_m,
                    "single_ridge_decay": terrain_upwash.slope_decay,
                    "station_incidence_deg": deg,
                    "peak_incidence_deg": peak,
                    "note": "the surface slope is the z = 0 limit; the height-decayed slope is \
                             the general solution, not one exp(-2*pi*z/L) factor on the composed \
                             slope (which is only right for a single ridge, and is reported as \
                             single_ridge_decay); a case that states hills without a height is \
                             refused rather than flown at ground level",
                });
            }
            (r, headline, 0.0)
        }
        SolverChoice::Propwash { wing, propeller } => {
            // `solve_propwash_vlm` wraps the flat lattice: it has no station
            // list, so a swept or raised wing in the scene would be solved as an
            // unswept flat one while the case said otherwise. Refuse instead of
            // substituting. The assembly's angles count too, because an assembly
            // wins over the inline wing above.
            let (pw_sweep, pw_dihedral) =
                reported_wing_angles(scene, (wing.sweep_deg, wing.dihedral_deg))?;
            if pw_sweep != 0.0 || pw_dihedral != 0.0 {
                return Err(SceneRunError::PropwashWingPlanform {
                    sweep_deg: pw_sweep,
                    dihedral_deg: pw_dihedral,
                });
            }
            // Precedence: an aircraft assembly wins over the inline
            // configs. The assembly freestream is derived from the
            // scene Reynolds number, the atmosphere viscosity, and
            // the wing mean chord (V = Re * nu / MAC); density comes
            // from the atmosphere.
            let (wing_cfg, prop_cfg) = match &scene.aircraft {
                Some(assembly) => {
                    let wing_cfg = aircraft_to_vlm_config(
                        assembly,
                        scene.operating_point.angle_of_attack_deg,
                        scene.operating_point.mach,
                    )
                    .map_err(|e| SceneRunError::Aircraft(e.to_string()))?;
                    let mac = assembly_mean_chord_m(assembly).ok_or_else(|| {
                        SceneRunError::Aircraft(format!(
                            "assembly '{}' has no wing: propwash needs a wing",
                            assembly.name
                        ))
                    })?;
                    let freestream = assembly_freestream_m_s(
                        scene.operating_point.reynolds_number,
                        atmo.kinematic_viscosity_m2_s,
                        mac,
                    )
                    .map_err(|e| SceneRunError::Aircraft(e.to_string()))?;
                    let prop_cfg = aircraft_to_propeller_config(
                        assembly,
                        freestream,
                        atmo.density_kg_m3,
                    )
                    .map_err(|e| SceneRunError::Aircraft(e.to_string()))?;
                    (wing_cfg, prop_cfg)
                }
                None => (to_vlm_config(wing, scene), to_propeller_config(propeller)),
            };
            let mut res = solve_propwash_vlm_with_hooks(&prop_cfg, &wing_cfg, &propulsion_hooks)
                .map_err(|e| SceneRunError::Propwash(e.to_string()))?;
            // The slipstream is one engine's, not the aircraft's: name it.
            // A twin-engine assembly solves only its first propeller engine,
            // and a result that did not say so was read as the twin's answer.
            if let Some(assembly) = &scene.aircraft {
                let mut names = propeller_engine_names(assembly);
                if !names.is_empty() {
                    res.engine_name = Some(names.remove(0));
                    res.unmodelled_propeller_engines = names;
                }
            }
            // The propwash solver models lift and thrust, not drag or moment:
            // the flat lattice has no drag polar and no moment integration, so
            // `cd`/`cm` are unproduced and stay zeroed — and the headline must
            // NOT claim attached flow for them. This used to read
            // `attached_flow: true` beside `cd: 0.0, cm: 0.0`, i.e. a
            // drag-free, moment-free wing presented as a measurement. The rule
            // the RANS channel, the Poiseuille channel and the GPU bench all
            // follow is that zeroed headline coefficients pair with
            // `attached_flow: false`; the measured numbers live in the
            // results: thrust, power, efficiency and the clean -> propwash
            // lift.
            let headline = HeadlineCoefficients {
                cl: res.propwash_cl,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["propwash"] = serde_json::to_value(&res)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["propwash_headline_note"] = json!(
                "drag and moment are not modelled by the propwash solver: headline cd/cm are 0.0 because no drag or moment is produced, not because the wing is drag-free, and attached_flow is false for that reason. The measured numbers are propwash.bemt.thrust_n / power_w / efficiency and the clean_cl -> propwash_cl lift."
            );
            (r, headline, 0.0)
        }
        SolverChoice::Unsteady { unsteady } => {
            // A gust case must say where it flies. The solver used to type
            // `60.0` m and `4.0` m/s into its Dryden filter for every scene, so
            // every unsteady case flew the same turbulence; preflight refuses
            // this first, and the same refusal here keeps a direct dispatch from
            // inventing a flight condition.
            let (altitude_m, wind_20ft_m_s) = if unsteady.enable_gust {
                let altitude = unsteady
                    .altitude_m
                    .ok_or(SceneRunError::UnsteadyGustWeather {
                        field: "altitude_m",
                    })?;
                let wind = unsteady
                    .wind_20ft_m_s
                    .ok_or(SceneRunError::UnsteadyGustWeather {
                        field: "wind_20ft_m_s",
                    })?;
                (altitude, wind)
            } else {
                // No gust: the filter is fed zero wind, so the altitude only
                // names a length scale nothing reads. 0 m is the ground, and it
                // is not claimed to be a flight condition because the run reports
                // `enable_gust: false`.
                (0.0, 0.0)
            };
            let cfg = UnsteadyPitchConfig {
                chord_m: unsteady.chord_m,
                freestream_m_s: unsteady.freestream_m_s,
                mean_alpha_deg: unsteady.mean_alpha_deg,
                amp_alpha_deg: unsteady.amp_alpha_deg,
                reduced_freq_k: unsteady.reduced_freq_k,
                static_stall_deg: unsteady.static_stall_deg,
                steps_per_cycle: unsteady.steps_per_cycle,
                cycles: unsteady.cycles,
                enable_gust: unsteady.enable_gust,
                seed: scene.seed,
                altitude_m,
                wind_20ft_m_s,
            };
            if cfg.steps_per_cycle == 0 || cfg.cycles == 0 {
                return Err(SceneRunError::Unsteady(
                    "steps_per_cycle and cycles must be non-zero".to_string(),
                ));
            }
            let res = solve_unsteady_pitch_gust(&cfg)
                .map_err(|e| SceneRunError::Unsteady(e.to_string()))?;
            let headline = HeadlineCoefficients {
                cl: res.peak_cl,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["unsteady"] = json!({
                "peak_cl": res.peak_cl,
                "min_cl": res.min_cl,
                "hysteresis_delta_cl_at_mean": res.hysteresis_delta_cl_at_mean,
                "sample_count": res.samples.len(),
                "gust": res.gust,
                "samples": res.samples,
            });
            (r, headline, 0.0)
        }
        SolverChoice::Rans { rans } => {
            if rans.nx == 0 || rans.ny == 0 || rans.nz == 0 {
                return Err(SceneRunError::RansInvalidGrid {
                    nx: rans.nx,
                    ny: rans.ny,
                    nz: rans.nz,
                });
            }
            let cfg = RansConfig {
                model: match rans.model {
                    RansModelChoice::SpalartAllmaras => RansModel::SpalartAllmaras,
                    RansModelChoice::KOmegaSst => RansModel::KOmegaSst,
                },
                reynolds: rans.reynolds,
                freestream_u: rans.freestream_u,
                iterations: rans.iterations,
            };
            // A failed RANS solve is an error. It used to come back as a
            // zeroed report (`cd_total: 0.0`, `separated_cells: 0`), which
            // reads as an attached frictionless body rather than a failure.
            let out = match &rans.mesh_path {
                // An imported mesh has its own geometry, so it is solved as it
                // is; `geometry` only chooses between the code-built meshes.
                Some(path) => {
                    let ref_chord = rans.ref_chord_m.ok_or_else(|| {
                        SceneRunError::RansImportNeedsReference {
                            path: path.clone(),
                            field: "ref_chord_m",
                        }
                    })?;
                    let ref_area =
                        rans
                            .ref_area_m2
                            .ok_or_else(|| SceneRunError::RansImportNeedsReference {
                                path: path.clone(),
                                field: "ref_area_m2",
                            })?;
                    let msh = std::fs::read_to_string(path).map_err(|source| {
                        SceneRunError::ReadRansMesh {
                            path: path.clone(),
                            source,
                        }
                    })?;
                    let mesh =
                        UnstructuredFluidMesh::from_gmsh_msh2(&msh).map_err(|e| {
                            SceneRunError::RansSolve(format!("importing '{path}': {e}"))
                        })?;
                    let law = rans.wall_function.unwrap_or(RansWallFunction::Log);
                    let ucfg = UnstructuredRansConfig {
                        model: match rans.model {
                            RansModelChoice::SpalartAllmaras => RansModel::SpalartAllmaras,
                            RansModelChoice::KOmegaSst => RansModel::KOmegaSst,
                        },
                        reynolds: rans.reynolds,
                        freestream_u: rans.freestream_u,
                        ref_area,
                        ref_chord,
                        iterations: rans.iterations,
                        moment_ref_m: rans.moment_ref_m.unwrap_or([0.0; 3]),
                        inlet_pressure_pa: rans.inlet_pressure_pa,
                        target_mass_flow: rans.target_mass_flow,
                        use_wall_function: law != RansWallFunction::Off,
                        scalable_wall_function: law == RansWallFunction::Scalable,
                        use_second_order_convection: true,
                        momentum_residual_tol: rans.momentum_residual_tol,
                        max_iterations: rans.max_iterations,
                    };
                    ucfg.validate()
                        .map_err(|e| SceneRunError::RansSolve(e.to_string()))?;
                    let res = solve_unstructured_rans_cancellable_with_hooks(
                &mesh,
                &ucfg,
                cancel,
                &rans_hooks,
            )
                        .map_err(|e| match e {
                            UnstructuredRansError::Cancelled { .. } => {
                                SceneRunError::Cancelled(e.to_string())
                            }
                            other => SceneRunError::RansSolve(other.to_string()),
                        })?;
                    let headline = HeadlineCoefficients {
                        cl: res.cl,
                        cd: res.cd,
                        cm: res.cm_z,
                        attached_flow: false,
                    };
                    let residual = res.final_residual;
                    let mut r = base(&scene.solver);
                    r["rans"] = serde_json::to_value(&res)
                        .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
                    // Where the geometry came from, and how much of it there is:
                    // a run on an imported mesh is not reproducible from the
                    // scene alone unless the file is named.
                    r["rans_mesh"] = json!({
                        "path": path,
                        "cells": mesh.cells.len(),
                        "faces": mesh.faces.len(),
                    });
                    (r, headline, residual)
                }
                None => match rans.geometry {
                blackbird_core::RansGeometry::Airfoil => {
                    // An airfoil case goes to the unstructured solver, which
                    // integrates the wall faces and reports lift and moment. The
                    // structured channel solver has no body to integrate, so its
                    // drag-only headline is not used here.
                    let (grid_nx, grid_ny) = (rans.nx, rans.ny);
                    if grid_nx < 16 || grid_ny < 8 {
                        return Err(SceneRunError::RansSolve(format!(
                            "airfoil RANS needs a surface count of at least 16 and a radial                              count of at least 8; got {grid_nx} x {grid_ny}"
                        )));
                    }
                    // The mesher builds NACA 0012. A different section would be
                    // solved as 0012, so it is refused by name.
                    match &scene.airfoil {
                        Some(AirfoilSource::Naca4 { code }) if code.trim() == "0012" => {}
                        other => {
                            return Err(SceneRunError::RansSolve(format!(
                                "the airfoil RANS mesh is NACA 0012 only; this scene asks for                                  {other:?}. Use the panel or VLM solver for another section, or                                  set airfoil to NACA 0012"
                            )));
                        }
                    }
                    let ucfg = UnstructuredRansConfig {
                        model: match rans.model {
                            RansModelChoice::SpalartAllmaras => RansModel::SpalartAllmaras,
                            RansModelChoice::KOmegaSst => RansModel::KOmegaSst,
                        },
                        reynolds: rans.reynolds,
                        freestream_u: rans.freestream_u,
                        ref_area: 1.0,
                        ref_chord: 1.0,
                        iterations: rans.iterations,
                        moment_ref_m: [0.25, 0.0, 0.0],
                        inlet_pressure_pa: None,
                        target_mass_flow: None,
                        // The scene names the law; absent is the classic log
                        // law, which is what every existing case measured.
                        use_wall_function: rans.wall_function
                            != Some(blackbird_core::RansWallFunction::Off),
                        scalable_wall_function: rans.wall_function
                            == Some(blackbird_core::RansWallFunction::Scalable),
                        use_second_order_convection: true,
                        momentum_residual_tol: rans.momentum_residual_tol,
                        max_iterations: rans.max_iterations,
                    };
                    ucfg.validate()
                        .map_err(|e| SceneRunError::RansSolve(e.to_string()))?;
                    let msh2 = UnstructuredFluidMesh::generate_airfoil_msh2(
                        grid_nx,
                        grid_ny,
                        scene.operating_point.angle_of_attack_deg,
                        15.0,
                        rans.first_height_m,
                    )
                    .map_err(|e| SceneRunError::RansSolve(e.to_string()))?;
                    let mesh = UnstructuredFluidMesh::from_gmsh_msh2(&msh2)
                        .map_err(|e| SceneRunError::RansSolve(e.to_string()))?;
                    let res = solve_unstructured_rans_cancellable_with_hooks(
                &mesh,
                &ucfg,
                cancel,
                &rans_hooks,
            )
                        .map_err(|e| match e {
                            UnstructuredRansError::Cancelled { .. } => {
                                SceneRunError::Cancelled(e.to_string())
                            }
                            other => SceneRunError::RansSolve(other.to_string()),
                        })?;
                    // Attached flow is not claimed: this solver has no stall
                    // model, so the flag stays false and the results carry the
                    // residual the coefficients came with.
                    let headline = HeadlineCoefficients {
                        cl: res.cl,
                        cd: res.cd,
                        cm: res.cm_z,
                        attached_flow: false,
                    };
                    let residual = res.final_residual;
                    let mut r = base(&scene.solver);
                    r["rans"] = serde_json::to_value(&res)
                        .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
                    (r, headline, residual)
                }
                blackbird_core::RansGeometry::Step => {
                    let res = solve_rans_3d_cancellable(&cfg, rans.nx, rans.ny, rans.nz, cancel)
                        .map_err(|e| match e {
                            RansError::Cancelled { .. } => {
                                SceneRunError::Cancelled(e.to_string())
                            }
                            other => SceneRunError::RansSolve(other.to_string()),
                        })?;
                    // The block-channel solver integrates no body: drag only.
                    let headline = HeadlineCoefficients {
                        cl: 0.0,
                        cd: res.cd_total,
                        cm: 0.0,
                        attached_flow: false,
                    };
                    let residual = res.final_residual;
                    let mut r = base(&scene.solver);
                    r["rans"] = serde_json::to_value(&res)
                        .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
                    (r, headline, residual)
                }
            }
            };
            out
        }
        SolverChoice::Cht { cht } => {
            // The built-in CHT solver (`crate::cht`): solid conduction across
            // the wall coupled to convection at the wetted interface. A
            // non-physical input is refused by name there, not clamped here.
            let cfg = ChtConfig {
                wall_thickness_m: cht.wall_thickness_m,
                k_solid_w_mk: cht.k_solid_w_mk,
                h_conv_w_m2k: cht.h_conv_w_m2k,
                t_base_k: cht.t_base_k,
                t_fluid_inf_k: cht.t_fluid_inf_k,
                n_solid_cells: cht.n_solid_cells,
            };
            let res = solve_conjugate_heat_transfer(&cfg)
                .map_err(|e| SceneRunError::Cht(e.to_string()))?;
            // CHT produces temperatures and a heat flux, not lift/drag/moment:
            // the headline aero coefficients stay zero with attached_flow
            // false — zero here means "not produced", never a measured
            // coefficient (the rigid/LBM rule).
            let headline = HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["cht"] = serde_json::to_value(&res)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["cht_headline_note"] = json!(
                "conjugate heat transfer makes no aero coefficients: headline cl/cd/cm are 0.0 because this solver produces no lift, drag or moment, not because the wall is adiabatic, and attached_flow is false for that reason. The measured result is cht.t_interface_k / cht.heat_flux_w_m2 (with the analytic series-resistance values beside them)."
            );
            (r, headline, 0.0)
        }
        SolverChoice::LbmPoiseuilleCpu { lbm } => {
            if lbm.nx == 0 || lbm.ny == 0 || lbm.nz == 0 || lbm.ny < 3 {
                return Err(SceneRunError::LbmInvalidGrid {
                    nx: lbm.nx,
                    ny: lbm.ny,
                    nz: lbm.nz,
                });
            }
            // A diverged lattice has no profile: it used to come back as
            // whatever the collapse produced and was written to results.
            let profile = crate::lbm::solve_lbm_poiseuille_cpu_cancellable(
                lbm.nx as usize,
                lbm.ny as usize,
                lbm.nz as usize,
                lbm.steps as usize,
                lbm.omega as f64,
                lbm.body_fx as f64,
                cancel,
            )
            .map_err(|e| match e {
                crate::lbm::LbmError::Cancelled { .. } => {
                    SceneRunError::Cancelled(e.to_string())
                }
                other => SceneRunError::LbmSolve(other.to_string()),
            })?;
            let u_max = profile.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // A periodic Poiseuille channel has no body and no angle of attack,
            // so it has no lift, drag or moment. This used to report
            // `cl: u_max`, i.e. a peak lattice speed dressed as a lift
            // coefficient. The peak speed is a real measurement and it lives in
            // the results as `lbm_poiseuille_cpu.u_max`.
            let headline = HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["lbm_poiseuille_cpu"] = json!({
                "nx": lbm.nx,
                "ny": lbm.ny,
                "nz": lbm.nz,
                "steps": lbm.steps,
                "omega": lbm.omega,
                "body_fx": lbm.body_fx,
                "u_max": u_max,
                "profile": profile,
            });
            (r, headline, 0.0)
        }
        SolverChoice::GpuLbmBench { .. } => return Err(SceneRunError::GpuHandledByAdapter),
        SolverChoice::Extension { .. } => {
            // An extension solver is implemented by a *loaded* extension, and
            // `run_scene` holds no registry: the host that booted one calls
            // `run_scene_with_host`, which answers this arm before the solve.
            // Reaching here means the scene asked for a mod that is not in
            // this process, and inventing an answer would be worse than
            // refusing by name.
            return Err(SceneRunError::ExtensionNotHosted {
                address: extension_request_label(&scene.solver),
            });
        }
        SolverChoice::Rigid { rigid } => {
            // R3: the XPBD evolution actually solves the scene
            // (preflight above refused every incomplete rigid input).
            // The result is the labelled rigid state summary — final
            // body positions/velocities, steps, dt, energy — and the
            // headline aero coefficients stay zero with
            // attached_flow false: this solver computes no lift, drag,
            // or moment, and zero here means "not produced", never a
            // measured coefficient (the LBM-bench rule).
            let mut rigid_scene = blackbird_rigid::RigidScene::from_params(rigid)
                .map_err(|e| SceneRunError::Rigid(e.to_string()))?;
            let report = blackbird_rigid::RigidSolver::default()
                .run(&mut rigid_scene)
                .map_err(|e| SceneRunError::Rigid(e.to_string()))?;
            let headline = HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["rigid"] = serde_json::to_value(&report)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["rigid_headline_note"] = json!(
                "rigid-body XPBD evolution: headline cl/cd/cm are 0.0 because this solver produces no aero coefficients, not because the bodies are force-free. The measured result is rigid.bodies (final positions/velocities) with steps, dt, contact and energy summary."
            );
            (r, headline, 0.0)
        }
        SolverChoice::Structures { scene: struct_scene } => {
            // The structural FEA solver (`blackbird-structures`): the bridge
            // parses the opaque payload through `StructScene::from_json_str`
            // (schema version gate included) and runs its own preflight again
            // as a backstop. Preflight above already refused a bad payload by
            // name; a refusal here keeps the same `Preflight` shape.
            let out = crate::structures::run_structures_scene(struct_scene, project_root)
                .map_err(|e| match e {
                    crate::structures::StructuresError::BadScene(message) => {
                        SceneRunError::Preflight {
                            code: "bad_structures_scene".to_string(),
                            message,
                        }
                    }
                    crate::structures::StructuresError::Preflight { code, message } => {
                        SceneRunError::Preflight { code, message }
                    }
                    crate::structures::StructuresError::Solve(message) => {
                        SceneRunError::Structures(message)
                    }
                })?;
            // Structural FEA produces displacements, reactions and stresses,
            // not lift/drag/moment: the headline aero coefficients stay zero
            // with attached_flow false, the rigid/CHT/LBM rule. Zero here
            // means "not produced", never a measured coefficient.
            let headline = HeadlineCoefficients {
                cl: 0.0,
                cd: 0.0,
                cm: 0.0,
                attached_flow: false,
            };
            let mut r = base(&scene.solver);
            r["structures"] = serde_json::to_value(&out.results)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["structures_receipt"] = serde_json::to_value(&out.receipt)
                .map_err(|e| SceneRunError::Serialize(e.to_string()))?;
            r["structures_headline_note"] = json!(
                "structural FEA: headline cl/cd/cm are 0.0 because this solver produces no aero coefficients, not because the structure is unloaded. The measured result is structures.max_displacement_m / max_abs_axial_stress_pa / max_von_mises_pa / load_path, with the structural receipt under structures_receipt (its scene_hash covers solver.structures.scene, not the enclosing case scene)."
            );
            (r, headline, 0.0)
        }
        }
    };

    // A non-finite headline would serialize as JSON nulls beside a
    // success receipt (span 1e308 m did exactly that, adversarial
    // cycle 5). Refuse by name instead; preflight caps the known
    // overflow inputs, this is the backstop for the rest.
    if !headline.cl.is_finite() || !headline.cd.is_finite() || !headline.cm.is_finite() {
        return Err(SceneRunError::NonFiniteHeadline {
            solver: scene.solver.name().to_string(),
            cl: headline.cl,
            cd: headline.cd,
            cm: headline.cm,
        });
    }

    add_unconsumed_input_notes(scene, &mut results);

    // A cancel that landed during a solver with no polling loop (panel,
    // VLM, propwash, unsteady — all short direct solves) discards the
    // result here: no receipt, no coefficients for a cancelled run.
    if cancel.is_cancelled() {
        return Err(SceneRunError::Cancelled(format!(
            "{} solve finished after cancellation was requested; its result is discarded",
            scene.solver.name()
        )));
    }

    sink(ProgressEvent::IterationResidual {
        solver: scene.solver.name().to_string(),
        iteration: 1,
        residual,
    });
    sink(ProgressEvent::RunningCoefficients {
        solver: scene.solver.name().to_string(),
        cl: headline.cl,
        cd: headline.cd,
        cm: headline.cm,
    });

    // Provenance: what touched this run. Empty for an unmodded run, and the
    // receipt then serializes exactly as it did before extensions existed.
    let extensions = host
        .as_deref()
        .map(|h| h.applied_for_scene(scene))
        .unwrap_or_default();
    let receipt = build_receipt_with_extensions(
        scene,
        &scene_hash,
        format!("run-{}", &scene_hash[..12.min(scene_hash.len())]),
        "cpu".to_string(),
        &results,
        headline,
        extensions,
    )?;
    results["results_hash"] = Value::String(receipt.results_hash.clone());
    sink(ProgressEvent::Done {
        solver: scene.solver.name().to_string(),
        residual,
    });
    Ok(SceneRunOutput {
        receipt,
        results,
        residual,
    })
}

pub fn to_vlm_config(
    wing: &blackbird_core::WingConfig,
    scene: &CaseScene,
) -> VlmWingConfig {
    VlmWingConfig {
        span_m: wing.span_m,
        root_chord_m: wing.root_chord_m,
        tip_chord_m: wing.tip_chord_m,
        n_span: wing.n_span,
        n_chord: wing.n_chord,
        alpha_deg: scene.operating_point.angle_of_attack_deg,
        mach: scene.operating_point.mach,
        ground_height_m: wing.ground_height_m,
    }
}

/// The lattice stations a scene wing describes, or `None` for the flat sheet.
///
/// An unswept, untapered-in-`z` wing is the flat sheet the lattice has always
/// solved, and it keeps that path bit for bit: returning `None` here is what
/// makes an old scene's answer unchanged. A vertical offset (`z_le`) or a
/// leading-edge shear (`x_le`) is geometry the flat sheet cannot express, so it
/// is handed to the station lattice instead.
pub fn wing_planform_stations(
    wing: &blackbird_core::WingConfig,
) -> Option<Vec<crate::vlm::VlmStation>> {
    if wing.sweep_deg == 0.0 && wing.dihedral_deg == 0.0 {
        return None;
    }
    Some(crate::vlm::stations_from_planform(
        wing.span_m,
        wing.root_chord_m,
        wing.tip_chord_m,
        wing.sweep_deg,
        wing.dihedral_deg,
    ))
}

pub fn to_propeller_config(p: &blackbird_core::PropellerParams) -> PropellerConfig {
    PropellerConfig {
        radius_m: p.radius_m,
        hub_radius_m: p.hub_radius_m,
        num_blades: p.num_blades,
        rpm: p.rpm,
        pitch_deg_at_75pct: p.pitch_deg_at_75pct,
        chord_m: p.chord_m,
        freestream_m_s: p.freestream_m_s,
        rho_kg_m3: p.rho_kg_m3,
        y_center_m: p.y_center_m,
    }
}

pub fn gpu_lbm_params(scene: &CaseScene) -> Option<LbmParams> {
    match &scene.solver {
        SolverChoice::GpuLbmBench { lbm } => Some(*lbm),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn panel_scene() -> CaseScene {
        CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"t","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0}}"#,
        )
        .unwrap()
    }

    /// The whole `rans` result block for a Ladson case, so a study can read the
    /// residual history as well as the coefficients.
    fn ladson_rans(nx: usize, ny: usize, iterations: usize) -> serde_json::Value {
        // Env drive for the tolerance runs: LADSON_TOL (momentum residual
        // target) and LADSON_MAXIT (sweep cap). Absent: fixed count, as before.
        let tol = std::env::var("LADSON_TOL").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
        let maxit = std::env::var("LADSON_MAXIT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let scene_json = format!(
            r#"{{"schema_version":"0.1.0","case_name":"ladson","airfoil":{{"kind":"naca4","code":"0012"}},
            "operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":6000000.0}},
            "solver":{{"kind":"rans","rans":{{"geometry":"airfoil","model":"k_omega_sst",
            "reynolds":6000000.0,"freestream_u":1.0,"iterations":{iterations},"momentum_residual_tol":{tol},"max_iterations":{maxit},"nx":{nx},"ny":{ny},"nz":1}}}}}}"#
        );
        let scene = CaseScene::from_json_str(&scene_json).unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        out.results["rans"].clone()
    }

    fn ladson_case(nx: usize, ny: usize, iterations: usize) -> (f64, f64, f64, f64, f64, f64, usize) {
        let rans = ladson_rans(nx, ny, iterations);
        println!(
            "item4 drive: runs={} momentum_residual={:.3e} converged={} continuity={:.3e}",
            rans["iterations_run"].as_u64().unwrap_or(0),
            rans["momentum_residual"].as_f64().unwrap_or(f64::NAN),
            rans["converged_to_tolerance"].as_bool().unwrap_or(false),
            rans["final_residual"].as_f64().unwrap_or(f64::NAN)
        );
        (
            rans["cl"].as_f64().unwrap(),
            rans["cd"].as_f64().unwrap(),
            rans["cm_z"].as_f64().unwrap(),
            rans["cd_momentum"].as_f64().unwrap(),
            // `null` when the gap is undefined (a zero wall-face drag), which
            // the assertion below reports rather than panicking in the helper.
            rans["momentum_balance_error"].as_f64().unwrap_or(f64::NAN),
            rans["cd_pressure"].as_f64().unwrap(),
            rans["cell_count"].as_u64().unwrap() as usize,
        )
    }

    /// How many iterations the Ladson drag actually needs.
    ///
    /// The gate ran a flat 2000 iterations and asserted a coefficient, which is
    /// only meaningful if 2000 is past the point where the answer stops moving.
    /// Nothing checked that. This prints the drag at four iteration counts on
    /// the same grid, so the budget in the gate can be the measured one and the
    /// remaining change is stated rather than assumed. It is a hand-run study
    /// (about 25 minutes in a debug build), not part of the default suite. Run
    /// it with the test name `airfoil_rans_drag_converges`, `--ignored` and
    /// `--nocapture`; set `LADSON_ITERS=100,200,...` to choose the counts.
    #[test]
    #[ignore = "iteration study: about 25 minutes in a debug build, run by hand"]
    fn airfoil_rans_drag_converges_before_the_iteration_budget() {
        let counts: Vec<usize> = match std::env::var("LADSON_ITERS") {
            Ok(v) => v
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect(),
            Err(_) => vec![250, 500, 1000, 2000],
        };
        let mut prev: Option<(usize, f64)> = None;
        for n in counts {
            let r = ladson_rans(80, 40, n);
            let cd = r["cd"].as_f64().unwrap();
            let resid = r["momentum_residual"].as_f64().unwrap_or(f64::NAN);
            let cont = r["final_residual"].as_f64().unwrap_or(f64::NAN);
            let gap = r["momentum_balance_error"].as_f64().unwrap_or(f64::NAN);
            print!(
                "item4 iters {n:5}: cd {cd:.8} ({:+.2} counts from 0.00809), residual {resid:.3e}, \
                 continuity {cont:.3e}, balance gap {:.2}%",
                (cd - 0.00809) * 1.0e4,
                gap * 100.0
            );
            if let Some((pn, pcd)) = prev {
                print!(", change since {pn} iters {:+.2e}", cd - pcd);
            }
            println!();
            prev = Some((n, cd));
        }
    }

    /// Item 4 gate: the airfoil RANS headline must be lift, drag and moment
    /// from the wall faces, and the two drag routes must be reported.
    ///
    /// Reference stored before the run: Ladson NACA 0012 at Re 6e6, alpha 0,
    /// Cd = 0.00809 (Ladson, Brooks & Hill, NASA TM 4074, 1987). The 5-count
    /// band is NOT widened: this run misses it by 179 counts and says so.
    /// The 2000-sweep budget is not arbitrary - it is past the point where the
    /// drag stops moving. Measured on this grid (80x40 surface, 3,200 cells):
    /// 250 sweeps give `cd = 0.02605262`, 500 give `0.02601984`, and the
    /// stored ladder in `docs/VALIDATION_GATES.md` shows 1,000 / 2,000 /
    /// 8,000 / 20,000 sweeps all inside 0.026013..0.026064 while the residual
    /// falls to 8.9e-3. So the remaining 179-count gap is not iteration
    /// convergence and running longer cannot close it.
    ///
    /// The assertions are therefore about the *plumbing* - the headline really
    /// comes from the wall faces, and both drag routes are finite - while the
    /// accuracy is printed and recorded as a miss. Turning this into an
    /// accuracy assertion would be tuning to the reference.
    #[test]
    fn airfoil_rans_reports_lift_drag_moment_and_both_drag_routes() {
        let (cl, cd, cm, cd_mom, gap, cd_p, cells) = ladson_case(80, 40, 2000);
        println!(
            "item4: NACA0012 Re 6e6 alpha 0 on {cells} cells -> cl {cl:.6} cd {cd:.6}              (pressure {cd_p:.6}) cm {cm:.6}"
        );
        println!(
            "item4: cd(wall faces) {cd:.6} vs cd(boundary momentum balance) {cd_mom:.6},              gap {:.2}%",
            gap * 100.0
        );
        println!(
            "item4: published Ladson Cd 0.00809; this run {cd:.6} = {:+.1} counts (5-count band)",
            (cd - 0.00809) * 10_000.0
        );

        // The headline carries the measured solve, not the channel path's 0/0/0.
        
        assert!(cl.abs() < 0.05, "cl {cl} at alpha 0");
        assert!(cm.abs() < 0.1, "cm {cm} at alpha 0");
        assert!(cd > 0.0 && cd.is_finite(), "cd {cd}");
        assert!(cd_mom.is_finite(), "cd_momentum {cd_mom}");
        assert!(gap.is_finite(), "momentum_balance_error {gap}");

        let counts = (cd - 0.00809) * 10_000.0;
        if counts.abs() <= 5.0 {
            println!("item4 GATE: PASS, within 5 counts of the published value");
        } else {
            println!(
                "item4 GATE: NOT met, {counts:+.1} counts from the published value;                  recorded as a miss, band not widened"
            );
        }
    }

    /// The grid study behind the stated cause of the drag error.
    #[test]
    #[ignore = "grid study: about two minutes, run by hand"]
    fn airfoil_rans_drag_grid_study() {
        let grids: Vec<(usize, usize)> = match std::env::var("LADSON_GRID") {
            Ok(v) => v
                .split(',')
                .filter_map(|s| {
                    let mut it = s.split('x');
                    Some((it.next()?.trim().parse().ok()?, it.next()?.trim().parse().ok()?))
                })
                .collect(),
            Err(_) => vec![(80, 40), (120, 60), (160, 80)],
        };
        let mut prev: Option<(usize, f64)> = None;
        for (nx, ny) in grids {
            let (_, cd, _, cd_mom, gap, cd_p, cells) = ladson_case(nx, ny, 1200);
            let counts = (cd - 0.00809) * 10_000.0;
            println!(
                "item4 grid {nx}x{ny} ({cells} cells): cd {cd:.6} (pressure {cd_p:.6}) =                  {counts:+.1} counts; balance {cd_mom:.6} (gap {:.1}%)",
                gap * 100.0
            );
            if let Some((pcells, pcd)) = prev {
                // The order is only defined when both grids are on the same
                // side of the reference and neither error is zero. The old
                // expression divided by `(cd - ref).abs().max(1e-12)`, which
                // both floored a distance in counts and compared a signed
                // numerator against a magnitude, so a run that crossed the
                // reference printed `NaN` and a run that hit it exactly printed
                // a number manufactured by the floor.
                let e_now = cd - 0.00809;
                let e_prev = pcd - 0.00809;
                if e_now == 0.0 || e_prev == 0.0 {
                    println!("item4: observed order not defined, a grid lands exactly on the reference");
                } else if e_now.signum() != e_prev.signum() {
                    println!(
                        "item4: observed order not defined, the grids straddle the reference ({e_prev:+.3e} -> {e_now:+.3e})"
                    );
                } else {
                    let ratio = (e_prev / e_now).ln();
                    let h_ratio = (cells as f64 / pcells as f64).powf(0.5).ln();
                    println!(
                        "item4: observed order between those grids {:.2}",
                        ratio / h_ratio
                    );
                }
            }
            prev = Some((cells, cd));
        }
    }

    /// A scene's wind must reach the lattice, and must say what it did not model.
    ///
    /// Three things are checked, because each one was a way to get this wrong:
    ///
    /// 1. **Still air is still air.** `mean_speed_m_s = 0` with
    ///    `turbulence_intensity = 0` must reproduce the no-wind solve bit for
    ///    bit, or a scene that states calm weather would silently differ from one
    ///    that states nothing.
    /// 2. **A gust changes the answer, and the same seed changes it the same
    ///    way.** The gust is a frozen seeded field, so the difference must be
    ///    real and reproducible - not a random number that would make a receipt
    ///    meaningless.
    /// 3. **A crosswind is solved as sideslip, and the result says what that
    ///    does not include.** The lattice solves the crosswind's sideslip in
    ///    its boundary condition and force projection, so a 90 degree crosswind
    ///    scales the lift of this rectangular wing by `cos^2(beta)` (the exact
    ///    projected-aspect-ratio identity), reports the same `beta` in the
    ///    `wind` and `vlm` blocks, and still names what is not modelled (wake
    ///    skew, sideforce, crossflow drag). It must not leave `cl` untouched or
    ///    silently fold the angle in as incidence.
    #[test]
    fn a_scene_wind_reaches_the_vlm_and_reports_what_it_cannot_model() {
        let scene_for = |wind: &str| {
            let json = format!(
                r#"{{"schema_version":"0.1.0","case_name":"w","operating_point":
                   {{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0}},
                   "solver":{{"kind":"vlm","wing":{{"span_m":6.0,"root_chord_m":1.0,
                   "tip_chord_m":1.0,"n_span":12,"n_chord":4}}}},"wind":{wind}}}"#
            );
            CaseScene::from_json_str(&json).unwrap()
        };

        let still = run_scene(&scene_for("null"), &root()).unwrap();
        let cl_still = still.results["vlm"]["cl"].as_f64().unwrap();
        assert!(
            still.results.get("wind").is_none(),
            "a scene with no wind must not report a wind block"
        );

        // 1. Stated calm, no turbulence: identical answer, no wind block written.
        let calm = run_scene(
            &scene_for(r#"{"mean_speed_m_s":0.0,"turbulence_intensity":0.0,"flight_height_m":10.0}"#),
            &root(),
        )
        .unwrap();
        let cl_calm = calm.results["vlm"]["cl"].as_f64().unwrap();
        assert_eq!(
            cl_calm, cl_still,
            "stated calm weather must reproduce the still-air solve exactly"
        );

        // 2. A gust with a seed changes the answer, and repeating it does not.
        let gust = r#"{"mean_speed_m_s":8.0,"direction_deg":0.0,"turbulence_intensity":0.15,
                       "length_scale_m":100.0,"flight_height_m":10.0,"seed":7}"#;
        let a = run_scene(&scene_for(gust), &root()).unwrap();
        let b = run_scene(&scene_for(gust), &root()).unwrap();
        let cl_a = a.results["vlm"]["cl"].as_f64().unwrap();
        let cl_b = b.results["vlm"]["cl"].as_f64().unwrap();
        assert_eq!(cl_a, cl_b, "the same seed must give the same gust");
        let wind = &a.results["wind"];
        assert!(wind.is_object(), "a gusty scene must report its wind block");
        let peak = wind["peak_incidence_deg"].as_f64().unwrap();
        let peak_w = wind["peak_gust_w_m_s"].as_f64().unwrap();
        println!(
            "wind: airspeed {:.2} m/s, mean at flight height {:.2} m/s, peak gust w {:.3} m/s, \
             peak incidence {:.3} deg, cl {:.6} vs still {:.6}",
            wind["airspeed_m_s"].as_f64().unwrap(),
            wind["mean_at_flight_height_m_s"].as_f64().unwrap(),
            peak_w,
            peak,
            cl_a,
            cl_still
        );
        assert!(peak_w > 0.0, "a seeded Dryden field must produce a gust");
        assert!(
            peak < 30.0,
            "the gust is {peak} deg, past the lattice's published validity band"
        );
        let stations = wind["station_incidence_deg"].as_array().unwrap();
        assert_eq!(
            stations.len(),
            12,
            "one incidence per span station, as the lattice takes"
        );
        let spread = stations
            .iter()
            .filter_map(|v| v.as_f64())
            .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        assert!(
            spread.1 - spread.0 > 0.0,
            "a frozen field varies along the span; every station is identical here"
        );

        // 3. A pure crosswind is a sideslip the lattice solves. The wind is
        // from +z, so its velocity is toward -z: negative lateral component
        // and a negative beta. The rectangular wing's lift scales by
        // cos^2(beta) exactly (projected aspect ratio), and the gust column is
        // untouched because a steady crosswind is no vertical gust.
        let cross = r#"{"mean_speed_m_s":5.0,"direction_deg":90.0,
                        "turbulence_intensity":0.0,"flight_height_m":10.0}"#;
        let c = run_scene(&scene_for(cross), &root()).unwrap();
        let cl_cross = c.results["vlm"]["cl"].as_f64().unwrap();
        let w = &c.results["wind"];
        let sideslip = w["sideslip_deg"].as_f64().unwrap();
        let lateral = w["lateral_m_s"].as_f64().unwrap();
        let forward = w["airspeed_m_s"].as_f64().unwrap() + w["axial_m_s"].as_f64().unwrap();
        assert!(lateral < -1.0, "a 90 deg wind blows toward -z: {lateral}");
        let expected_beta = lateral.atan2(forward).to_degrees();
        assert!(
            (sideslip - expected_beta).abs() < 1e-12,
            "the sideslip must be atan2(lateral, airspeed + axial): \
             {sideslip} vs {expected_beta}"
        );
        let cos2 = sideslip.to_radians().cos().powi(2);
        let expected_cl = cl_still * cos2;
        println!(
            "crosswind: sideslip {sideslip:.4} deg, cl {cl_cross:.9} vs still {cl_still:.9}, \
             expected cl*cos^2 {expected_cl:.9}"
        );
        assert!(
            (cl_cross - expected_cl).abs() <= 1e-9 * expected_cl.abs(),
            "a rectangular wing in sideslip must scale lift by cos^2(beta): \
             {cl_cross} vs {expected_cl}"
        );
        assert!(
            cl_cross < cl_still,
            "sideslip must reduce the lift of this wing: {cl_cross} vs {cl_still}"
        );
        assert_eq!(
            c.results["vlm"]["sideslip_deg"].as_f64().unwrap(),
            sideslip,
            "the wind block and the vlm result report the same solved beta"
        );
        let inc = &c.results["incidence"];
        assert_eq!(inc["sideslip_deg"].as_f64().unwrap(), sideslip);
        let expected_peak =
            (5.0_f64.to_radians().cos() * cos2.sqrt()).acos().to_degrees();
        assert!(
            (inc["peak_total_deg"].as_f64().unwrap() - expected_peak).abs() < 1e-9,
            "the incidence block reports the cone angle to the relative flow"
        );
        let wind_model = w["model"].as_str().unwrap();
        assert!(
            wind_model.contains("sideslip"),
            "the wind model must say the sideslip was solved: {wind_model}"
        );
        let not_modelled = w["not_modelled"].as_str().unwrap();
        assert!(
            not_modelled.contains("wake skew") && not_modelled.contains("sideforce"),
            "the result must name what sideslip still does not model: {not_modelled}"
        );

        // 4. A pure headwind is axial only, so beta is zero and the incidence
        // path is the exact old arithmetic: cl is bit-identical to still air.
        let head = r#"{"mean_speed_m_s":10.0,"direction_deg":0.0,
                       "turbulence_intensity":0.0,"flight_height_m":10.0}"#;
        let h = run_scene(&scene_for(head), &root()).unwrap();
        assert_eq!(
            h.results["vlm"]["cl"].as_f64().unwrap(),
            cl_still,
            "a headwind with no gust and no crosswind leaves the lattice's coefficients \
             bit-identical; it only scales the forces through the airspeed"
        );
        assert!(
            h.results["vlm"].get("sideslip_deg").is_none(),
            "zero sideslip takes the plain path and writes no sideslip slot"
        );
        assert_eq!(
            h.results["vlm"]["spanwise_cl"],
            still.results["vlm"]["spanwise_cl"],
            "zero-sideslip span loading is bit-identical to still air"
        );

        // 5. A crosswind on a swept VLM scene reaches the station lattice as a
        // solved sideslip and rolls the wing, with the roll odd in the wind's
        // sign. This is the station + sideslip + hooks path together.
        let swept_for = |direction: f64| {
            let json = format!(
                r#"{{"schema_version":"0.1.0","case_name":"swept-wind","operating_point":
                   {{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0}},
                   "solver":{{"kind":"vlm","wing":{{"span_m":10.0,"root_chord_m":1.5,
                   "tip_chord_m":1.0,"sweep_deg":15.0,"n_span":24,"n_chord":4}}}},
                   "wind":{{"mean_speed_m_s":5.0,"direction_deg":{direction},
                   "turbulence_intensity":0.0,"flight_height_m":10.0}}}}"#
            );
            run_scene(&CaseScene::from_json_str(&json).unwrap(), &root()).unwrap()
        };
        let plus = swept_for(90.0);
        let minus = swept_for(270.0);
        let roll_p = plus.results["vlm"]["roll_moment_coeff"].as_f64().unwrap();
        let roll_m = minus.results["vlm"]["roll_moment_coeff"].as_f64().unwrap();
        let beta_p = plus.results["vlm"]["sideslip_deg"].as_f64().unwrap();
        let beta_m = minus.results["vlm"]["sideslip_deg"].as_f64().unwrap();
        println!(
            "swept wind: beta {beta_p:.3} / {beta_m:.3} deg -> roll {roll_p:.6e} / {roll_m:.6e}"
        );
        assert!(beta_p * beta_m < 0.0, "the wind directions are opposite sideslip");
        assert!(roll_p.abs() > 1e-6, "a swept wing in sideslip must roll: {roll_p}");
        assert!(
            (roll_p + roll_m).abs() < 1e-9 * roll_p.abs(),
            "roll must be odd in sideslip: {roll_p} vs {roll_m}"
        );
    }

    /// A lattice asked past its band must still answer, and must not call it
    /// attached flow.
    ///
    /// Measured before this gate existed: a 6 m wing at 5 deg over 6 m hills
    /// with a 40 m wavelength wanted 45.8 deg of orographic upwash at the
    /// steepest station, the lattice returned `cl = 3.5976`, and the headline
    /// said `attached_flow: true`. The coefficient is the correct solution of
    /// the linear problem, so the solve is not wrong - but nothing anywhere said
    /// the number had left the region where a wing behaves like that, and a
    /// consumer reading `cl 3.6, attached` would believe it.
    ///
    /// Three cases, and the third is the physics the model is for: the same
    /// ridge, flown high, is inside the band. An orographic upwash decays as
    /// `exp(-2*pi*z/L)`, so the height is what decides this - not the hill.
    #[test]
    fn an_incidence_past_the_band_is_reported_and_flags_attached_flow_false() {
        let scene_for = |hill_m: f64, wavelength_m: f64, alpha: f64, height_m: f64| {
            let json = format!(
                r#"{{"schema_version":"0.1.0","case_name":"steep","operating_point":
                   {{"angle_of_attack_deg":{alpha},"reynolds_number":1000000.0,"mach":0.0}},
                   "solver":{{"kind":"vlm","wing":{{"span_m":6.0,"root_chord_m":1.0,
                   "tip_chord_m":1.0,"n_span":24,"n_chord":4}}}},
                   "flight_height_m":{height_m},
                   "terrain":{{"extent_m":240.0,"nx":48,"ny":48,
                   "hill_amplitude_m":{hill_m},"hill_wavelength_m":{wavelength_m},"seed":0}}}}"#
            );
            CaseScene::from_json_str(&json).unwrap()
        };

        // Flat ground, modest alpha: inside the band, flag true.
        let gentle = run_scene(&scene_for(0.0, 90.0, 4.0, 30.0), &root()).unwrap();
        assert!(
            gentle.receipt.headline_coefficients.attached_flow,
            "4 deg on flat ground is attached flow"
        );
        let inc = &gentle.results["incidence"];
        assert_eq!(inc["past_band"], serde_json::json!(false));
        assert_eq!(inc["peak_total_deg"].as_f64().unwrap(), 4.0);

        // A cliff at 5 m: 6 m over 40 m is a 43 deg slope, and a wing that low
        // still sees exp(-2*pi*5/40) = 0.456 of it, which is 23 deg of upwash.
        let steep = run_scene(&scene_for(6.0, 40.0, 5.0, 5.0), &root()).unwrap();
        let inc = &steep.results["incidence"];
        let peak = inc["peak_total_deg"].as_f64().unwrap();
        println!(
            "incidence: peak total {peak:.2} deg on a 43 deg hillside at 5 m -> cl {:.4}, attached {}",
            steep.receipt.headline_coefficients.cl,
            steep.receipt.headline_coefficients.attached_flow
        );
        assert!(
            peak > blackbird_core::ATTACHED_FLOW_BAND_DEG,
            "the steep hill flown low must put a station past the band: {peak}"
        );
        assert!(
            !steep.receipt.headline_coefficients.attached_flow,
            "past the band the headline must not claim attached flow"
        );
        assert_eq!(inc["past_band"], serde_json::json!(true));
        assert_eq!(
            inc["attached_flow_band_deg"].as_f64().unwrap(),
            blackbird_core::ATTACHED_FLOW_BAND_DEG
        );
        assert!(
            inc["note"]
                .as_str()
                .unwrap()
                .contains("not the lift of an attached"),
            "the note must say what the number is not: {}",
            inc["note"]
        );
        // The solve still ran and still returned the linear answer.
        assert!(steep.receipt.headline_coefficients.cl > 0.0);

        // The same ridge flown at 60 m: the upwash is below the band, and the
        // solve says so. Without the height model this case would be the same
        // 28 deg as the low one.
        let high = run_scene(&scene_for(6.0, 40.0, 5.0, 60.0), &root()).unwrap();
        let inc = &high.results["incidence"];
        let peak_high = inc["peak_total_deg"].as_f64().unwrap();
        println!("incidence: same ridge at 60 m -> peak total {peak_high:.4} deg");
        assert!(
            high.receipt.headline_coefficients.attached_flow,
            "a ridge 60 m below the wing is inside the band, got {peak_high} deg"
        );
        assert!(
            (peak_high - 5.0).abs() < 0.5,
            "at 60 m the orographic term must be nearly gone from a 5 deg case: {peak_high}"
        );
    }

    /// Item 3 gate: a receipt says which gates ran and which did not, and an
    /// old receipt still parses.
    #[test]
    fn receipt_gate_note_records_the_mesh_and_the_unmet_gate() {
        // A receipt written before the field existed parses unchanged and
        // reads as "no note recorded", not as a failure.
        let old = r#"{"run_id":"r","scene_hash":"h","solver":"panel_2d",
            "solver_version":"0.1.0","seed":7,"host_gpu":"cpu","status":"completed",
            "results_hash":"rh","headline_coefficients":
            {"cl":0.5,"cd":0.01,"cm":-0.1,"attached_flow":true}}"#;
        let parsed: RunReceipt = serde_json::from_str(old).unwrap();
        assert!(parsed.gate_note.is_none(), "an old receipt must not invent a note");

        // A new airfoil RANS run carries the mesh and the measured miss. The
        // iteration count is small: the note records whatever this run
        // measured, and the 3,200-cell mesh is the one the plan names.
        let json = r#"{"schema_version":"0.1.0","case_name":"note","airfoil":
            {"kind":"naca4","code":"0012"},"operating_point":
            {"angle_of_attack_deg":0.0,"reynolds_number":6000000.0},
            "solver":{"kind":"rans","rans":{"geometry":"airfoil","model":"k_omega_sst",
            "reynolds":6000000.0,"freestream_u":1.0,"iterations":200,
            "nx":80,"ny":40,"nz":1}}}"#;
        let scene = CaseScene::from_json_str(json).unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        let note = out.receipt.gate_note.expect("a new receipt must carry a note");
        println!(
            "gate note: cells {:?}, run {:?}, skipped {:?}, reference {}",
            note.mesh_cells, note.gates_run, note.gates_skipped, note.reference
        );
        assert_eq!(note.mesh_cells, Some(3200));
        assert!(
            note.gates_run.iter().any(|g| g.contains("S2 force and moment")),
            "the note must say what ran: {:?}",
            note.gates_run
        );
        assert!(
            note.gates_skipped.iter().any(|g| g.contains("S2 drag vs Ladson: NOT met")),
            "the note must carry the measured miss: {:?}",
            note.gates_skipped
        );
        assert!(note.reference.contains("0.00809"), "{}", note.reference);
    }

    #[test]
    fn dispatch_panel_matches_direct_solve() {
        let scene = panel_scene();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "panel_2d");
        assert_eq!(out.residual, 0.0);
        assert!(out.results["panel_2d"]["cl"].as_f64().unwrap() > 0.3);
        assert!(out.results["neuralfoil"].is_object());
        // Repeat run gives the same result hash.
        let out2 = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.results_hash, out2.receipt.results_hash);
    }

    #[test]
    fn dispatch_trainer_aircraft_vlm_matches_inline_wing() {
        // The trainer scene carries the assembly; the inline scene
        // below carries the same wing numbers directly. Same solver,
        // same inputs: CL must match within 1e-9.
        let raw = std::fs::read_to_string(root().join("cases/aircraft_trainer/scene.json"))
            .unwrap();
        let scene = CaseScene::from_json_str(&raw).unwrap();
        assert_eq!(scene.aircraft.as_ref().unwrap().name, "trainer");
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "vlm");

        let inline = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"wing","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"n_span":9,"n_chord":4}}}"#,
        )
        .unwrap();
        let out_inline = run_scene(&inline, &root()).unwrap();
        let cl_a = out.results["vlm"]["cl"].as_f64().unwrap();
        let cl_b = out_inline.results["vlm"]["cl"].as_f64().unwrap();
        assert!((cl_a - cl_b).abs() < 1e-9, "cl {cl_a} vs {cl_b}");
    }

    #[test]
    fn dispatch_trainer_aircraft_propwash_runs() {
        let raw = std::fs::read_to_string(root().join("cases/aircraft_trainer/scene_prop.json"))
            .unwrap();
        let scene = CaseScene::from_json_str(&raw).unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "propwash");
        assert!(out.results["propwash"]["bemt"]["thrust_n"].as_f64().unwrap() > 0.0);
        assert!(
            out.results["propwash"]["propwash_cl"].as_f64().unwrap()
                > out.results["propwash"]["clean_cl"].as_f64().unwrap()
        );
        // The trainer is a twin: the slipstream is engine_left's only, and
        // the result must say so instead of reading as the twin's answer.
        assert_eq!(
            out.results["propwash"]["engine_name"].as_str(),
            Some("engine_left"),
            "results: {}",
            out.results["propwash"]
        );
        assert_eq!(
            out.results["propwash"]["unmodelled_propeller_engines"],
            serde_json::json!(["engine_right"]),
            "results: {}",
            out.results["propwash"]
        );
        // A5: the propwash solver produces lift and thrust, not drag or
        // moment, so the headline must not present cd/cm as measurements:
        // zeroed coefficients pair with `attached_flow: false` (the RANS
        // channel / Poiseuille / bench rule), and the results carry a note
        // naming where the measured numbers live.
        let h = &out.receipt.headline_coefficients;
        assert!(h.cl > 0.2, "headline cl: {}", h.cl);
        assert_eq!(h.cd, 0.0);
        assert_eq!(h.cm, 0.0);
        assert!(
            !h.attached_flow,
            "headline claims attached flow beside unproduced cd/cm: {:?}",
            h
        );
        assert_eq!(
            out.results["propwash_headline_note"].as_str(),
            Some("drag and moment are not modelled by the propwash solver: headline cd/cm are 0.0 because no drag or moment is produced, not because the wing is drag-free, and attached_flow is false for that reason. The measured numbers are propwash.bemt.thrust_n / power_w / efficiency and the clean_cl -> propwash_cl lift."),
            "results: {}",
            out.results
        );
    }

    #[test]
    fn dispatch_jet_aircraft_propwash_errors_clearly() {
        let raw = std::fs::read_to_string(root().join("cases/aircraft_trainer/scene_prop.json"))
            .unwrap();
        let mut scene = CaseScene::from_json_str(&raw).unwrap();
        // Swap the first engine to a jet: propwash must refuse it.
        let assembly = scene.aircraft.as_mut().unwrap();
        for c in &mut assembly.components {
            if c.name == "engine_left" {
                if let blackbird_core::ComponentParams::Engine {
                    engine_kind,
                    propeller,
                    jet,
                    ..
                } = &mut c.params
                {
                    *engine_kind = blackbird_core::EngineKind::Jet;
                    *propeller = None;
                    *jet = Some(blackbird_core::JetNumbers {
                        thrust_n: 5000.0,
                        exhaust_velocity_m_s: 300.0,
                    });
                }
            }
        }
        let err = run_scene(&scene, &root()).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("propwash needs a propeller engine"),
            "error was: {message}"
        );
    }

    #[test]
    fn dispatch_vlm_without_airfoil() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"wing","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":24,"n_chord":4}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "vlm");
        assert!(out.results["vlm"]["cl"].as_f64().unwrap() > 0.1);
    }

    #[test]
    fn dispatch_panel_without_airfoil_fails_at_preflight() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"nofoil","operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        assert!(
            matches!(&err, SceneRunError::Preflight { code, .. } if code.as_str() == "missing_airfoil"),
            "{err}"
        );
    }

    #[test]
    fn dispatch_rigid_without_bodies_fails_at_preflight() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"rigid-empty","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rigid","rigid":{"bodies":[]}}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        assert!(
            matches!(&err, SceneRunError::Preflight { code, .. } if code.as_str() == "rigid_no_bodies"),
            "{err}"
        );
    }

    #[test]
    fn dispatch_rigid_valid_scene_solves_without_fabricated_coefficients() {
        // R3+R5: a complete rigid scene actually solves — the crate
        // drops 0.5 m onto the plane and rests there — and the
        // headline aero coefficients stay zero because none are
        // produced, with the rigid state summary as the result.
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"rigid-box-drop","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rigid","rigid":{"gravity_m_s2":[0.0,-9.81,0.0],"dt_s":0.0166667,"steps":60,"bodies":[{"name":"ground","mass_kg":0.0,"position_m":[0.0,0.0,0.0],"is_static":true,"shape":{"kind":"plane","normal":[0.0,1.0,0.0],"offset_m":0.0}},{"name":"crate","mass_kg":2.0,"position_m":[0.0,1.0,0.0],"shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}]}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "rigid");
        let headline = out.receipt.headline_coefficients;
        assert_eq!((headline.cl, headline.cd, headline.cm), (0.0, 0.0, 0.0));
        assert!(!headline.attached_flow);
        let rigid = &out.results["rigid"];
        assert_eq!(rigid["steps"].as_u64(), Some(60));
        let crate_y = rigid["bodies"][1]["position_m"][1].as_f64().unwrap();
        assert!(
            (crate_y - 0.5).abs() < 0.02,
            "crate rests on the plane at y {crate_y}"
        );
        assert!(out.results["rigid_headline_note"]
            .as_str()
            .unwrap()
            .contains("no aero coefficients"));
    }

    #[test]
    fn dispatch_rans_reports_real_residual() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"rans","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":3000000.0},"solver":{"kind":"rans","rans":{"model":"k_omega_sst","reynolds":3000000.0,"freestream_u":1.0,"iterations":10,"nx":12,"ny":8,"nz":4}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "rans");
        assert!(out.results["rans"]["cd_total"].as_f64().unwrap() >= 0.0);
        // Residual comes from the solver, not a fixed constant.
        assert_eq!(
            out.residual,
            out.results["rans"]["final_residual"].as_f64().unwrap()
        );
    }

    #[test]
    fn dispatch_cht_reports_interface_temperature_and_flux() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"cht","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000000.0},"solver":{"kind":"cht","cht":{"wall_thickness_m":0.02,"k_solid_w_mk":160.0,"h_conv_w_m2k":250.0,"t_base_k":400.0,"t_fluid_inf_k":288.15,"n_solid_cells":20}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "cht");
        let cht = &out.results["cht"];
        let t_iface = cht["t_interface_k"].as_f64().unwrap();
        let analytic = cht["analytic_t_interface_k"].as_f64().unwrap();
        assert!(
            (t_iface - analytic).abs() / analytic.abs() < 1e-6,
            "t_interface {t_iface} vs analytic {analytic}"
        );
        assert!(cht["heat_flux_w_m2"].as_f64().unwrap() > 0.0);
        assert_eq!(cht["solid_temps_k"].as_array().unwrap().len(), 20);
        // No aero coefficients are produced: zero headline + false flag.
        assert_eq!(out.receipt.headline_coefficients.cl, 0.0);
        assert!(!out.receipt.headline_coefficients.attached_flow);
        assert!(out.results["cht_headline_note"]
            .as_str()
            .unwrap()
            .contains("no aero coefficients"));

        // A non-physical CHT input is refused at preflight, by name.
        let bad = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"cht_bad","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000000.0},"solver":{"kind":"cht","cht":{"wall_thickness_m":0.0}}}"#,
        )
        .unwrap();
        let err = run_scene(&bad, &root()).unwrap_err();
        assert!(
            matches!(&err, SceneRunError::Preflight { code, .. } if code == "bad_cht_input"),
            "{err}"
        );
    }

    #[test]
    fn dispatch_unsteady_and_propwash_complete() {
        let unsteady = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"u","operating_point":{"angle_of_attack_deg":10.0,"reynolds_number":1000000.0},"solver":{"kind":"unsteady","unsteady":{"chord_m":1.0,"freestream_m_s":30.0,"mean_alpha_deg":10.0,"amp_alpha_deg":10.0,"reduced_freq_k":0.1,"static_stall_deg":13.5,"steps_per_cycle":30,"cycles":1,"enable_gust":false}}}"#,
        )
        .unwrap();
        let out = run_scene(&unsteady, &root()).unwrap();
        assert_eq!(out.receipt.solver, "unsteady");
        assert!(out.results["unsteady"]["sample_count"].as_u64().unwrap() > 0);

        let propwash = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"pw","operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"solver":{"kind":"propwash","wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"n_span":12,"n_chord":2},"propeller":{"radius_m":0.45,"hub_radius_m":0.08,"num_blades":2,"rpm":4500.0,"pitch_deg_at_75pct":22.0,"chord_m":0.06,"freestream_m_s":25.0,"rho_kg_m3":1.225,"y_center_m":0.0}}}"#,
        )
        .unwrap();
        let out = run_scene(&propwash, &root()).unwrap();
        assert_eq!(out.receipt.solver, "propwash");
        assert!(out.results["propwash"]["bemt"]["thrust_n"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn dispatch_lbm_cpu_small_grid() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"lbm","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"lbm_poiseuille_cpu","lbm":{"nx":4,"ny":9,"nz":2,"steps":30,"omega":1.0,"body_fx":0.00001}}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        assert_eq!(out.receipt.solver, "lbm_poiseuille_cpu");
        assert_eq!(out.results["lbm_poiseuille_cpu"]["profile"].as_array().unwrap().len(), 9);
    }

    #[test]
    fn dispatch_gpu_bench_is_rejected_by_cpu_path() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"gpu","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"gpu_lbm_bench","lbm":{"nx":8,"ny":8,"nz":8,"steps":1,"omega":1.2,"body_fx":0.0}}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        assert!(matches!(err, SceneRunError::GpuHandledByAdapter), "{err}");
    }

    #[test]
    fn dispatch_rans_zero_grid_fails_before_solve() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"bad","operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},"solver":{"kind":"rans","rans":{"reynolds":1000.0,"freestream_u":1.0,"iterations":1,"nx":0,"ny":8,"nz":4}}}"#,
        )
        .unwrap();
        let err = run_scene(&scene, &root()).unwrap_err();
        // Cycle 5 adversarial: the zero grid is refused by name at
        // preflight (rans_grid_budget) before dispatch, so validate
        // and run agree; the solver-side RansInvalidGrid remains as
        // the backstop for callers that bypass preflight.
        assert!(
            matches!(&err, SceneRunError::Preflight { code, .. } if code == "rans_grid_budget"),
            "{err}"
        );
    }

    #[test]
    fn run_scene_with_events_emits_ordered_events_and_preserves_hashes() {
        let scene = CaseScene::first_flight_naca0012_scene().unwrap();
        let plain = run_scene(&scene, &root()).unwrap();
        let mut events = Vec::new();
        let with_ev = run_scene_with_events(&scene, &root(), |ev| events.push(ev)).unwrap();
        assert_eq!(plain.receipt.scene_hash, with_ev.receipt.scene_hash);
        assert_eq!(plain.receipt.results_hash, with_ev.receipt.results_hash);
        assert_eq!(events.len(), 4);
        assert!(matches!(events[0], ProgressEvent::TierChosen { .. }));
        assert!(matches!(events[1], ProgressEvent::IterationResidual { .. }));
        assert!(matches!(events[2], ProgressEvent::RunningCoefficients { .. }));
        assert!(matches!(events[3], ProgressEvent::Done { .. }));
    }

    /// A wing over hills must not return the flat-ground answer. Flat ground
    /// must return the flat-ground answer exactly.
    #[test]
    fn terrain_reaches_the_vlm_or_says_it_cannot() {
        let make = |terrain: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"hills",
                    "operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0}},
                    "solver":{{"kind":"vlm","wing":{{"span_m":6.0,"root_chord_m":1.0,
                      "tip_chord_m":1.0,"n_span":24,"n_chord":4,
                      "ground_height_m":30.0}}}}{terrain}}}"#
            ))
            .unwrap()
        };
        let flat = make(r#","terrain":{"extent_m":240.0,"nx":48,"ny":48,
            "hill_amplitude_m":0.0,"hill_wavelength_m":90.0,"seed":7}"#);
        let hills = make(r#","terrain":{"extent_m":240.0,"nx":48,"ny":48,
            "hill_amplitude_m":8.0,"hill_wavelength_m":90.0,"seed":7}"#);
        let bare = make("");

        let bare_out = run_scene(&bare, &root()).unwrap();
        let flat_out = run_scene(&flat, &root()).unwrap();
        let hill_out = run_scene(&hills, &root()).unwrap();

        // Flat ground is the no-terrain case, bit for bit.
        assert_eq!(
            serde_json::to_string(&bare_out.results["vlm"]).unwrap(),
            serde_json::to_string(&flat_out.results["vlm"]).unwrap(),
            "flat terrain must reproduce the no-terrain solve"
        );
        assert!(flat_out.results.get("terrain").is_none());

        // Hills change the solve, and the change is stated.
        let hill_cl = hill_out.results["vlm"]["cl"].as_f64().unwrap();
        let bare_cl = bare_out.results["vlm"]["cl"].as_f64().unwrap();
        assert!(
            (hill_cl - bare_cl).abs() > 1.0e-6,
            "a hill field returned the flat-ground lift: {hill_cl} vs {bare_cl}"
        );
        let terrain = hill_out.results.get("terrain").expect("terrain is reported");
        assert_eq!(terrain["consumed_by"], "vlm");
        let inc = terrain["station_incidence_deg"].as_array().unwrap();
        assert_eq!(inc.len(), 24, "one incidence per span station");
        assert!(inc.iter().any(|v| v.as_f64().unwrap() != 0.0));
        // The sign convention: a rising slope ahead of the wing adds incidence.
        let upwash = terrain_station_incidence(
            &hills,
            &to_vlm_config(
                match &hills.solver {
                    SolverChoice::Vlm { wing } => wing,
                    _ => unreachable!(),
                },
                &hills,
            ),
        )
        .expect("hills give an incidence field")
        .expect("a hill field has a slope");
        for (i, inc) in upwash.station_incidence_rad.iter().enumerate() {
            let _ = i;
            assert!(inc.is_finite());
        }
        // The decay is the model's own statement of height: 30 m over a 90 m
        // wavelength leaves exp(-2*pi/3) = 0.1225 of the surface slope. It is
        // reported as the single-ridge limit, not applied to the field.
        assert_eq!(upwash.flight_height_m, 30.0);
        assert!(
            (upwash.slope_decay - (-std::f64::consts::TAU / 3.0).exp()).abs() < 1e-12,
            "decay {} vs exp(-2*pi*z/L)",
            upwash.slope_decay
        );

        // And the *applied* field is the general one, not that single factor.
        // This ground sums three ripples, so the two models cannot coincide;
        // asserting they differ is what stops the wiring from reverting to the
        // one-ripple answer and still passing the sign/magnitude checks above.
        // Compare at one station, not a peak of the whole field against a peak
        // of the span: the field's steepest point is 33 deg of contact slope
        // somewhere off the span line, so a peak-to-peak comparison would differ
        // for the wrong reason. Same point, same ground slope, two models.
        let field = hills.terrain.as_ref().unwrap().to_terrain().unwrap();
        let cell = field.extent_m / (field.nx.max(2) - 1) as f64;
        let x_probe = 0.25 * 0.5 * (1.0 + 1.0);
        let y_mid = 0.0;
        let surface = (field.height_at(x_probe + cell, y_mid)
            - field.height_at(x_probe - cell, y_mid))
            / (2.0 * cell);
        let one_factor_rad = (surface * upwash.slope_decay).atan();
        let applied_rad = upwash.station_incidence_rad[upwash.station_incidence_rad.len() / 2];
        // The comparison is relative, so its premise has to be checked rather
        // than floored: a one-ripple answer of 0 rad would make any relative
        // test true, and a `max(1e-9)` divisor would hide that.
        assert!(
            one_factor_rad.abs() > 1.0e-6,
            "the one-ripple answer collapsed to {one_factor_rad} rad, so a \
             relative comparison would be vacuous"
        );
        assert!(
            (applied_rad - one_factor_rad).abs() / one_factor_rad.abs() > 0.10,
            "the solve applied the one-ripple factor on a three-ripple field: \
             {:.4} deg vs {:.4} deg",
            applied_rad.to_degrees(),
            one_factor_rad.to_degrees()
        );
    }

    /// A rise in the flight direction must produce positive incidence: the
    /// A scene's sweep and dihedral reach the lattice.
    ///
    /// The planform was display-only: a case could state a swept wing, the
    /// viewer drew it swept, and `solve_vlm_wing` solved an unswept sheet. Two
    /// things have to be true now — an unswept scene must produce exactly the
    /// answer it produced before (so no old case silently changes), and a swept
    /// one must produce a measurably different one.
    #[test]
    fn a_scene_wing_with_sweep_is_solved_on_the_station_lattice() {
        let root = root();
        let base = r#"{"schema_version":"0.1.0","case_name":"sweep",
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},
            "solver":{"kind":"vlm","wing":{"span_m":6.0,"root_chord_m":1.0,
              "tip_chord_m":1.0,"n_span":24,"n_chord":4"#;
        let scene = |extra: &str| {
            let mut json = format!("{base}{extra}");
            // Close the wing, the solver block and the scene.
            json.push_str("}}}");
            CaseScene::from_json_str(&json).expect("valid scene")
        };

        let flat = run_scene(&scene(""), &root).expect("flat wing solves");
        let flat_again = run_scene(&scene(",\"sweep_deg\":0.0"), &root).expect("0 deg solves");
        assert_eq!(
            flat.results["vlm"]["cl"], flat_again.results["vlm"]["cl"],
            "a stated 0 degree sweep must be the same case as no sweep"
        );
        assert_eq!(
            flat.results["planform"]["consumed_by"],
            "vlm flat sheet",
            "an unswept wing must keep the flat path"
        );

        let swept = run_scene(&scene(",\"sweep_deg\":30.0"), &root).expect("swept wing solves");
        let cl_flat = flat.results["vlm"]["cl"].as_f64().unwrap();
        let cl_swept = swept.results["vlm"]["cl"].as_f64().unwrap();
        assert_eq!(
            swept.results["planform"]["consumed_by"],
            "vlm station lattice",
            "a swept wing must be solved on the station lattice"
        );
        assert_eq!(swept.results["planform"]["sweep_deg"], 30.0);
        assert!(
            cl_swept < cl_flat * 0.98,
            "30 deg sweep must cut lift, got {cl_swept} vs {cl_flat}"
        );

        // Dihedral is geometry too: it changes the induced field.
        let raised =
            run_scene(&scene(",\"dihedral_deg\":6.0"), &root).expect("raised wing solves");
        let cl_raised = raised.results["vlm"]["cl"].as_f64().unwrap();
        assert!(
            (cl_raised - cl_flat).abs() > 1.0e-9,
            "a 6 deg dihedral was solved as the flat wing"
        );

        // Both at once compose with the station list rather than picking one.
        let both = run_scene(
            &scene(",\"sweep_deg\":20.0,\"dihedral_deg\":5.0"),
            &root,
        )
        .expect("swept and raised solves");
        assert_eq!(both.results["planform"]["sweep_deg"], 20.0);
        assert_eq!(both.results["planform"]["dihedral_deg"], 5.0);
        assert!(both.results["vlm"]["cl"].as_f64().unwrap().is_finite());
    }

    /// Propwash wraps the flat lattice, so it must refuse a planform it cannot
    /// consume instead of solving the wing unswept.
    #[test]
    fn propwash_refuses_a_wing_planform_it_cannot_solve() {
        let root = root();
        let json = r#"{"schema_version":"0.1.0","case_name":"pw",
            "operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},
            "solver":{"kind":"propwash",
              "wing":{"span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,
                      "n_span":8,"n_chord":2,"sweep_deg":25.0},
              "propeller":{"radius_m":0.6,"hub_radius_m":0.1,"num_blades":3,
                           "rpm":6000.0,"pitch_deg_at_75pct":20.0,"chord_m":0.06,
                           "freestream_m_s":30.0,"rho_kg_m3":1.225,
                           "y_center_m":0.0}}}"#;
        let scene = CaseScene::from_json_str(json).expect("valid scene");
        let err = run_scene(&scene, &root).expect_err("a swept propwash wing must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("unswept") && msg.contains("25"),
            "the refusal must name the reason and the angle: {msg}"
        );
    }

    /// ground pushes the air up, which raises the local angle of attack.
    #[test]
    fn a_rising_slope_adds_incidence_and_a_falling_one_removes_it() {
        let cfg = VlmWingConfig {
            span_m: 4.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            n_span: 8,
            n_chord: 2,
            alpha_deg: 2.0,
            mach: 0.0,
            ground_height_m: None,
        };
        let scene = |json: &str| CaseScene::from_json_str(json).unwrap();
        let base = r#"{"schema_version":"0.1.0","case_name":"slope",
            "operating_point":{"angle_of_attack_deg":2.0,"reynolds_number":1000000.0},
            "solver":{"kind":"vlm","wing":{"span_m":4.0,"root_chord_m":1.0,
              "tip_chord_m":1.0,"n_span":8,"n_chord":2,"ground_height_m":5.0}}"#;
        // The analytic hill field is a sum of sines, so pick x = 0 and read the
        // slope of the terrain the spec actually builds rather than assuming it.
        let rising = scene(&format!(
            r#"{base},"terrain":{{"extent_m":40.0,"nx":40,"ny":40,
               "hill_amplitude_m":2.0,"hill_wavelength_m":20.0,"seed":0}}}}"#
        ));
        let upwash = terrain_station_incidence(&rising, &cfg)
            .expect("the scene states a height")
            .expect("a hill field has a slope");
        let inc = &upwash.station_incidence_rad;
        let terrain = rising.terrain.unwrap().to_terrain().unwrap();
        let cell = terrain.extent_m / (terrain.nx - 1) as f64;
        let x_probe = 0.25;
        // The mid span station of a 4 m span with 8 panels sits at y = 0.25.
        let y = 0.25;
        let slope = (terrain.height_at(x_probe + cell, y) - terrain.height_at(x_probe - cell, y))
            / (2.0 * cell);
        assert!(slope.abs() > 1.0e-6, "test needs a real slope, got {slope}");
        // The model is the surface slope attenuated by the stated height, so the
        // sign is the slope's sign and the magnitude is strictly smaller.
        let expected = (slope * upwash.slope_decay).atan();
        assert!(
            expected.abs() < slope.atan().abs(),
            "a wing aloft must see less upwash than the surface slope: {expected} vs {}",
            slope.atan()
        );
        for v in inc {
            // Every station sits at the same x here, so the slope differs only
            // by the terrain's y variation; the sign must still follow the slope.
            assert!(v.is_finite());
        }
        let mid = inc[cfg.n_span / 2];
        assert_eq!(mid.signum(), expected.signum(), "upwash sign must follow the slope");
        // And the solve must be the general kernel, not one scalar factor: this
        // ground sums three ripples and its 40 m extent is only two wavelengths,
        // so the two models cannot agree by accident.
        assert!(
            (mid - expected).abs() > 1.0e-3,
            "the solve applied the one-ripple factor: {mid} vs {expected}"
        );
        assert!(
            mid.abs() < slope.atan().abs(),
            "a wing aloft must see less upwash than the contact slope"
        );
    }

    /// A scene solves a RANS case on a mesh it **imported**, not one built in
    /// code: the file's physical-group names choose the boundary conditions and
    /// the file's geometry is what is integrated.
    ///
    /// This is S1's letter. The mesh here is the solver's own airfoil generator
    /// written to a file, so what the test exercises is the scene -> file ->
    /// boundary-condition-by-name path and the reference lengths, not the
    /// mesher.
    /// Removes a scratch file when it goes out of scope, including on a
    /// panic. A test that panics midway used to leave its `.msh` behind in the
    /// temp directory.
    struct ScratchFile(std::path::PathBuf);

    impl Drop for ScratchFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn a_scene_runs_rans_on_an_imported_mesh() {
        let msh2 = UnstructuredFluidMesh::generate_airfoil_msh2(24, 20, 0.0, 15.0, 5.0e-3)
            .expect("airfoil mesh text");
        let path = std::env::temp_dir().join(format!(
            "blackbird_rans_import_{}.msh",
            std::process::id()
        ));
        let _scratch = ScratchFile(path.clone());
        std::fs::write(&path, &msh2).expect("write the mesh file");
        let json_path = path.display().to_string().replace('\\', "\\\\");
        let scene_json = format!(
            r#"{{"schema_version":"0.1.0","case_name":"imported",
            "airfoil":{{"kind":"naca4","code":"0012"}},
            "operating_point":{{"angle_of_attack_deg":0.0,"reynolds_number":100000.0}},
            "solver":{{"kind":"rans","rans":{{"mesh_path":"{json_path}",
            "ref_chord_m":1.0,"ref_area_m2":1.0,"reynolds":100000.0,"freestream_u":1.0,
            "iterations":20,"wall_function":"scalable","moment_ref_m":[0.25,0.0,0.0],
            "nx":24,"ny":20,"nz":1}}}}}}"#
        );
        let scene = CaseScene::from_json_str(&scene_json).expect("scene parses");
        let out = match run_scene(&scene, &root()) {
            Ok(out) => out,
            Err(e) => panic!("an imported RANS mesh must solve: {e}"),
        };
        let rans = &out.results["rans"];
        let cl = out.receipt.headline_coefficients.cl;
        let cd = out.receipt.headline_coefficients.cd;
        println!(
            "imported mesh: cells {} faces {} wall_law {} y+ {:?} -> cl {cl:.5} cd {cd:.5}",
            out.results["rans_mesh"]["cells"],
            out.results["rans_mesh"]["faces"],
            rans["wall_law"],
            rans["wall_y_plus_bins"]
        );
        assert_eq!(out.receipt.solver, "rans");
        assert_eq!(rans["wall_law"], "scalable", "the scene's own wall law");
        assert!(
            out.results["rans_mesh"]["cells"].as_u64().unwrap_or(0) > 0,
            "the run must record the imported mesh it solved"
        );
        assert_eq!(
            out.results["rans_mesh"]["path"].as_str(),
            Some(path.display().to_string().as_str())
        );
        assert!(cl.abs() < 0.05, "cl {cl} at alpha 0");
        assert!(cd > 0.0 && cd.is_finite(), "cd {cd}");
        assert!(!out.receipt.headline_coefficients.attached_flow);
    }

    /// An imported mesh with no stated reference chord is refused by name: the
    /// geometry is the file's, so the mass scale cannot be derived from it.
    #[test]
    fn an_imported_mesh_without_a_reference_chord_is_refused_by_name() {
        let scene_json = r#"{"schema_version":"0.1.0","case_name":"imported_bad",
            "airfoil":{"kind":"naca4","code":"0012"},
            "operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":100000.0},
            "solver":{"kind":"rans","rans":{"mesh_path":"does_not_matter.msh",
            "ref_area_m2":1.0,"reynolds":100000.0,"freestream_u":1.0,"iterations":5,
            "nx":24,"ny":20,"nz":1}}}"#;
        let scene = CaseScene::from_json_str(scene_json).expect("scene parses");
        let err = run_scene(&scene, &root()).expect_err("a missing reference must be refused");
        match &err {
            SceneRunError::RansImportNeedsReference { field, path } => {
                assert_eq!(*field, "ref_chord_m");
                assert_eq!(path, "does_not_matter.msh");
            }
            other => panic!("expected RansImportNeedsReference, got {other}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("ref_chord_m"), "{msg}");
        assert!(msg.contains("bounding box"), "the message must name the alternative it refuses: {msg}");
    }

    /// Adversarial cycle 5, remaining-broken 2+3: a VLM run over a
    /// trainer assembly returned wing-only coefficients with no
    /// results note naming the unmodelled fuselage/nacelles/engines,
    /// and material assignments (even an unknown material) were
    /// silently unconsumed. Results now name both; the headline is
    /// the wing-only answer, unchanged.
    #[test]
    fn vlm_results_name_unmodelled_components_and_unconsumed_materials() {
        let components = r#"{"name":"main_wing","kind":"wing","material":"Al 7075-T6","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}},{"name":"fuselage","kind":"fuselage","params":{"kind":"fuselage","length_m":6.0,"max_radius_m":0.8,"axial_stations":13,"radial_points":24}},{"name":"engine_left","kind":"engine","params":{"kind":"engine","engine_kind":"propeller","housing":{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,"axial_stations":6,"radial_points":24},"position":[0.5,1000.0,0.0],"propeller":{"radius_m":0.45,"num_blades":2,"rpm":4500.0}}}"#;
        let scene = |components: &str, extra: &str| {
            CaseScene::from_json_str(&format!(
                r#"{{"schema_version":"0.1.0","case_name":"adv5-vlm","operating_point":{{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0}},"solver":{{"kind":"vlm"}},"aircraft":{{"name":"trainer","components":[{components}]}}{extra}}}"#
            ))
            .unwrap()
        };
        let extra = r#","named_selections":[{"name":"wing_sel","target":{"kind":"aircraft_component","component":"main_wing"}}],"material_assignments":[{"selection":"wing_sel","material":"Unobtainium-9000"}]"#;
        let out = run_scene(&scene(components, extra), &root()).unwrap();
        let note = &out.results["aircraft_not_modelled"];
        let unmodelled: Vec<&str> = note["unmodelled_components"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(unmodelled, ["fuselage", "engine_left"]);
        assert_eq!(note["modelled_components"][0]["name"], "main_wing");
        let materials = &out.results["materials_not_consumed"];
        assert_eq!(materials["material_assignments"][0]["material"], "Unobtainium-9000");
        assert_eq!(materials["component_materials"][0]["material"], "Al 7075-T6");
        // Headline is exactly the wing-only assembly's headline: the
        // notes label the answer, they do not change it.
        let wing_only = components.split("},{").next().unwrap().to_string() + "}";
        let wing_out = run_scene(&scene(&wing_only, ""), &root()).unwrap();
        assert_eq!(
            out.receipt.headline_coefficients.cl,
            wing_out.receipt.headline_coefficients.cl
        );
        assert!(wing_out.results.get("aircraft_not_modelled").is_none());
        // The wing-only scene still carries its component material,
        // so that note fires; a scene with neither gets no keys.
        assert!(wing_out.results.get("materials_not_consumed").is_some());
        let plain = run_scene(&panel_scene(), &root()).unwrap();
        assert!(plain.results.get("aircraft_not_modelled").is_none());
        assert!(plain.results.get("aircraft_not_consumed").is_none());
        assert!(plain.results.get("materials_not_consumed").is_none());
    }

    /// Adversarial cycle 5 loop: a panel scene carrying an aircraft
    /// assembly ignored it whole. Results say so by name.
    #[test]
    fn panel_results_name_unconsumed_aircraft() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"adv5-panel","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},"solver":{"kind":"panel2d"},"aircraft":{"name":"trainer","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]}}"#,
        )
        .unwrap();
        let out = run_scene(&scene, &root()).unwrap();
        let note = &out.results["aircraft_not_consumed"];
        assert_eq!(note["aircraft"], "trainer");
        assert_eq!(note["components"][0]["name"], "main_wing");
        assert!(note["note"].as_str().unwrap().contains("does not read"));
    }

    /// Adversarial cycle 8: validate warned wind/terrain not
    /// consumed but results said nothing, and a mesh spec / named
    /// selections were silent at both stages. A rigid scene stating
    /// all four now names all four in results; headline unchanged.
    #[test]
    fn rigid_results_name_unconsumed_wind_terrain_mesh_selections() {
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"adv8-rigid",
                "operating_point":{"angle_of_attack_deg":0.0,"reynolds_number":1000.0},
                "wind":{"mean_speed_m_s":12.0,"direction_deg":30.0,"flight_height_m":50.0},
                "terrain":{"extent_m":1000.0,"nx":33,"ny":33,"hill_amplitude_m":20.0,"hill_wavelength_m":400.0},
                "mesh":{"size_field":{"kind":"uniform","h_max":0.5},"physical_groups":[{"name":"solid","dimension":3}]},
                "named_selections":[{"name":"solid_sel","target":{"kind":"physical_group","group":"solid"}}],
                "solver":{"kind":"rigid","rigid":{"steps":5,"bodies":[
                    {"name":"ground","mass_kg":0.0,"position_m":[0.0,0.0,0.0],"is_static":true,
                     "shape":{"kind":"plane","normal":[0.0,1.0,0.0],"offset_m":0.0}},
                    {"name":"crate","mass_kg":1.0,"position_m":[0.0,0.5,0.0],
                     "shape":{"kind":"box","half_extents_m":[0.5,0.5,0.5]}}]}}}"#,
        )
        .unwrap();
        // Validate and run agree on the four codes.
        let report = blackbird_core::preflight(&scene);
        assert!(report.ok, "blockers: {:?}", report.blockers);
        for code in [
            "wind_not_consumed",
            "terrain_not_consumed",
            "mesh_not_consumed",
            "selections_not_consumed",
        ] {
            assert!(
                report.warnings.iter().any(|w| w.code == code),
                "preflight must warn {code}: {:?}",
                report.warnings
            );
        }
        let out = run_scene(&scene, &root()).unwrap();
        for key in [
            "wind_not_consumed",
            "terrain_not_consumed",
            "mesh_not_consumed",
            "selections_not_consumed",
        ] {
            assert!(
                out.results[key]["note"]
                    .as_str()
                    .unwrap_or("")
                    .contains("does not read"),
                "results must name {key}: {}",
                out.results
            );
        }
        assert_eq!(
            out.results["mesh_not_consumed"]["physical_groups"][0]["name"],
            "solid"
        );
        assert_eq!(
            out.results["selections_not_consumed"]["selections"][0],
            "solid_sel"
        );
        assert_eq!(out.receipt.headline_coefficients.cl, 0.0);
        // A plain scene gains none of the keys (hash unchanged there).
        let plain = run_scene(&panel_scene(), &root()).unwrap();
        for key in [
            "wind_not_consumed",
            "terrain_not_consumed",
            "terrain_partially_consumed",
            "mesh_not_consumed",
            "selections_not_consumed",
        ] {
            assert!(plain.results.get(key).is_none(), "plain scene gained {key}");
        }
    }
}

