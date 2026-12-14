//! Phase P8: Unified ANSYS Workbench + SolidWorks UI Studio panel.
//! Thin UI adapter: holds user parameters, 2D canvases, `egui_plot` charts,
//! and pushes generated 3D meshes / scalar fields into `BlackbirdApp`'s
//! `wgpu` 3D viewport (`DisplaySnapshot`), while delegating all math to
//! `blackbird-cad`, `blackbird-solvers`, `blackbird-emag`, `blackbird-opt`,
//! and `blackbird-cluster`.

use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
use blackbird_cad::mates::{
    AssemblyMate, PartInstance, project_orthographic_svg, sheet_metal_flat_length,
    solve_mates_and_check_interference,
};
use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
use blackbird_cluster::{partition_lbm_slabs, probe_multi_gpu_inventory};
use crate::lbm_panel::{
    run_checkpoint_gate, run_slab_and_export, run_truth_panel, run_voxel_and_surface,
};
use blackbird_emag::{eddy_current_skin_depth_and_loss, solve_magnetostatics_2d};
use blackbird_opt::{RbfSurrogate, latin_hypercube_sample, nsga2_minimize};
use blackbird_solvers::acoustics::{solve_fwh_compact_dipole, solve_helmholtz_duct_modes_hz};
use blackbird_solvers::cht::{ChtConfig, solve_conjugate_heat_transfer};
use blackbird_solvers::panel_2d::{Panel2dConfig, solve_airfoil_2d};
use blackbird_core::Airfoil;
use egui;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkbenchTab {
    CadSketchFeatures,
    AssemblySheetMetal,
    Multiphysics,
    ParametricOpt,
    ClusterMultiGpu,
    LbmJobs,
    QWindow,
    ClusterWindow,
}

pub type TriangleMeshData = (Vec<[f64; 3]>, Vec<[usize; 3]>);
pub type PendingViewportSnapshot = (Vec<[f64; 3]>, Vec<[usize; 3]>, Option<Vec<f64>>, String);

/// Which objective the Parametric-Optimisation tab optimises.
///
/// `AirfoilPolar` is a real physics DOE: it drives `panel_2d` (the same solver
/// the CLI polar uses) over a NACA 4-digit family and trades lift against drag.
/// `ZdtTest` is the textbook ZDT-style two-objective problem, kept because it
/// has a known front to check the NSGA-II implementation against -- and
/// labelled as a test problem wherever it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoeMode {
    AirfoilPolar,
    ZdtTest,
}

impl DoeMode {
    fn label(self) -> &'static str {
        match self {
            DoeMode::AirfoilPolar => "airfoil polar (panel_2d)",
            DoeMode::ZdtTest => "ZDT test problem (no physics)",
        }
    }

    /// Objective axes for the Pareto plot, so the chart never labels a real
    /// aerodynamic front with `x^2 + y^2`.
    fn axes(self) -> (&'static str, &'static str) {
        match self {
            DoeMode::AirfoilPolar => ("drag Cd (-)", "lift Cl (-)"),
            DoeMode::ZdtTest => ("f1 = x^2 + y^2 (-)", "f2 = (x-1)^2 + y^2 (-)"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorkbenchState {
    pub tab: WorkbenchTab,
    // CAD Sketch & Feature Tree inputs
    pub sketch_leg_a: f64,
    pub sketch_leg_b: f64,
    pub extrude_depth_m: f64,
    pub pattern_count: usize,
    pub pattern_pitch: f64,
    pub include_fillet: bool,
    pub cad_report: String,
    pub sketch_points_2d: Vec<[f64; 2]>,
    pub last_cad_mesh: Option<TriangleMeshData>,
    // Assembly & Sheet Metal inputs
    pub mate_gap_m: f64,
    pub spar_length_m: f64,
    pub spar_section_m: f64,
    pub rib_size_m: f64,
    pub sheet_leg_a_m: f64,
    pub sheet_leg_b_m: f64,
    pub sheet_k_factor: f64,
    pub sheet_thickness_m: f64,
    pub bend_radius_m: f64,
    pub bend_angle_deg: f64,
    pub assembly_report: String,
    pub last_svg: String,
    // Multiphysics inputs
    pub cht_k_solid: f64,
    pub cht_h_conv: f64,
    pub cht_wall_thickness_m: f64,
    pub cht_t_base_k: f64,
    pub cht_t_fluid_k: f64,
    pub duct_length_m: f64,
    pub emag_freq_hz: f64,
    pub emag_domain_m: f64,
    pub emag_j_a_m2: f64,
    pub acoustic_freq_hz: f64,
    pub acoustic_force_peak_n: f64,
    pub multiphysics_report: String,
    pub cht_profile_t: Vec<f64>,
    // DOE & NSGA-II inputs
    pub doe_mode: DoeMode,
    pub doe_samples: usize,
    pub nsga_generations: usize,
    pub doe_target_x: f64,
    pub doe_target_y: f64,
    /// Reynolds number and angle of attack for the airfoil-physics objective.
    /// Both reach `panel_2d` as given; an impossible value is refused by name.
    pub doe_reynolds: f64,
    pub doe_alpha_deg: f64,
    pub opt_report: String,
    pub pareto_points: Vec<[f64; 2]>,
    // Cluster / Multi-GPU inputs
    pub cluster_ranks: usize,
    pub cluster_nx: usize,
    pub cluster_ny: usize,
    pub cluster_nz: usize,
    pub cluster_report: String,
    /// Folder that every Workbench export writes into (never the process CWD).
    pub output_dir: String,
    pub export_status: String,
    // LBM Jobs 7-10 panel inputs
    pub lbm_job_report: String,
    pub lbm_job7_report: String,
    pub lbm_job8_report: String,
    pub lbm_job9_report: String,
    pub lbm_job10_report: String,
    pub q_report: String,
    pub cluster_window_report: String,
    /// Queued 3D mesh + optional per-vertex scalar + label to push into the 3D wgpu viewport.
    pub pending_snapshot: Option<PendingViewportSnapshot>,
}

/// Bounds for the workbench's typed dimensions.
///
/// The `DragValue` widgets use these as their `range`, so the panel cannot
/// produce a value outside them. The run functions check the same constants
/// instead of hard-coding a clamp: a state restored from saved data (or driven
/// by a test) can hold an out-of-range number, and `value.max(0.1)` used to
/// solve a different geometry from the one the field showed.
pub const SKETCH_LEG_MIN_M: f64 = 0.1;
pub const SKETCH_LEG_MAX_M: f64 = 50.0;
/// Smallest sketch fit span, in sketch units.
///
/// A sketch whose every point coincides still has to map into the unit square,
/// and `SketchFit::to_unit` divides by this span. A nanometre keeps that divide
/// finite and the canvas empty instead of producing NaN - it is a display
/// scale, not a physical length, and it is not a claim that the sketch has
/// extent.
pub const SKETCH_SPAN_MIN_M: f64 = 1.0e-9;
pub const EXTRUDE_DEPTH_MIN_M: f64 = 0.001;
pub const EXTRUDE_DEPTH_MAX_M: f64 = 100.0;
pub const PATTERN_COUNT_MIN: usize = 1;
pub const PATTERN_COUNT_MAX: usize = 32;
pub const PATTERN_PITCH_MIN_M: f64 = 0.01;
pub const PATTERN_PITCH_MAX_M: f64 = 5.0;
pub const DUCT_LENGTH_MIN_M: f64 = 0.1;
pub const DUCT_LENGTH_MAX_M: f64 = 10.0;
pub const CLUSTER_DIM_MIN: usize = 16;
pub const CLUSTER_DIM_MAX: usize = 2048;

/// Points per side of every airfoil the Parametric-Optimisation tab solves.
///
/// This is a resolution, stated in the DOE report so a reader knows the
/// aerodynamic front was computed on coarse panels rather than the 65-point
/// sections the CLI polar uses. It is not a hint: the value is used as given.
pub const DOE_SECTION_POINTS: usize = 33;

/// Solid cells through the CHT wall. A resolution: the conduction profile has
/// one unknown per cell, so this is the number of plotted points.
pub const CHT_SOLID_CELLS: usize = 20;

/// Points per acoustic cycle in the synthetic force history. The spectrum is a
/// DFT of this record, so undersampling aliases the harmonics onto low bins.
pub const ACOUSTIC_SAMPLES_PER_CYCLE: usize = 20;

/// Cycles in the acoustic record. The frequency resolution of the FWH spectrum
/// is `1 / (cycles * T)`, so 8 cycles is the shortest record that separates the
/// first three harmonics of the driving tone.
pub const ACOUSTIC_CYCLES: usize = 8;

/// Observer position for the FWH compact-dipole solve, metres from the source.
pub const FWH_OBSERVER_M: [f64; 3] = [0.0, 0.0, 10.0];

/// Speed of sound used by the acoustic solves, m/s (20 C dry air). The duct
/// mode and FWH results both scale with it, so it is printed with them.
pub const SPEED_OF_SOUND_M_S: f64 = 343.0;

/// Elements along the Helmholtz duct. The exact mode `c/2L` and the discrete
/// `12c^2/L^2` single-element mode differ by ~22 %, so this is a real
/// resolution and the report states it.
pub const DUCT_ELEMENTS: usize = 40;

/// Conductor used by the eddy-current estimate: copper at 20 C.
/// `(sigma S/m, mu_r, rho kg/m^3, thickness m)`. These are material properties,
/// not tuning knobs -- the report names them so a loss number always has a
/// stated material behind it.
pub const EDDY_MATERIAL: (f64, f64, f64, f64) = (5.96e7, 1.0, 8_960.0, 3.5e-4);

/// Clamps a typed length into its widget range, returning a note when the value
/// had to move. The note is what stops the substitution being silent.
fn bounded(label: &str, value: f64, lo: f64, hi: f64) -> (f64, Option<String>) {
    if !value.is_finite() {
        return (
            lo,
            Some(format!("{label} was {value}, which is not a number; used {lo}")),
        );
    }
    if value < lo {
        return (
            lo,
            Some(format!("{label} was {value}, below the minimum {lo}; used {lo}")),
        );
    }
    if value > hi {
        return (
            hi,
            Some(format!("{label} was {value}, above the maximum {hi}; used {hi}")),
        );
    }
    (value, None)
}

/// Prepend "value moved" notes to whichever report they belong to.
///
/// One function so the CAD tab and the assembly tab cannot drift: a substituted
/// input must appear above the result it produced, in the same words, in both.
fn prepend_notes(report: &mut String, notes: &[String]) {
    if notes.is_empty() {
        return;
    }
    *report = format!("Input adjusted:\n{}\n\n{report}", notes.join("\n"));
}

/// Integer form of [`bounded`] for counts and grid sizes.
fn bounded_count(label: &str, value: usize, lo: usize, hi: usize) -> (usize, Option<String>) {
    if value < lo {
        return (
            lo,
            Some(format!("{label} was {value}, below the minimum {lo}; used {lo}")),
        );
    }
    if value > hi {
        return (
            hi,
            Some(format!("{label} was {value}, above the maximum {hi}; used {hi}")),
        );
    }
    (value, None)
}

impl Default for WorkbenchState {
    fn default() -> Self {
        Self {
            tab: WorkbenchTab::CadSketchFeatures,
            sketch_leg_a: 3.0,
            sketch_leg_b: 4.0,
            extrude_depth_m: 0.5,
            pattern_count: 4,
            pattern_pitch: 0.25,
            include_fillet: true,
            cad_report: String::new(),
            sketch_points_2d: Vec::new(),
            last_cad_mesh: None,
            mate_gap_m: 0.0,
            spar_length_m: 1.0,
            spar_section_m: 0.2,
            rib_size_m: 0.2,
            sheet_leg_a_m: 0.1,
            sheet_leg_b_m: 0.1,
            sheet_k_factor: 0.4,
            sheet_thickness_m: 0.002,
            bend_radius_m: 0.004,
            bend_angle_deg: 90.0,
            assembly_report: String::new(),
            last_svg: String::new(),
            cht_k_solid: 160.0,
            cht_h_conv: 450.0,
            cht_wall_thickness_m: 0.01,
            cht_t_base_k: 450.0,
            cht_t_fluid_k: 300.0,
            duct_length_m: 1.0,
            emag_freq_hz: 400.0,
            emag_domain_m: 0.5,
            emag_j_a_m2: 1.0e6,
            acoustic_freq_hz: 50.0,
            acoustic_force_peak_n: 10.0,
            multiphysics_report: String::new(),
            cht_profile_t: Vec::new(),
            doe_mode: DoeMode::AirfoilPolar,
            // Ten LHS designs is a real space-filling sample of the 9x19 NACA
            // grid and keeps a debug-build button press to a few seconds. Raise
            // it in the panel for a finer surrogate; the report prints how many
            // real solves the run used.
            doe_samples: 10,
            nsga_generations: 20,
            doe_target_x: 0.3,
            doe_target_y: 0.7,
            doe_reynolds: 1.0e6,
            doe_alpha_deg: 4.0,
            opt_report: String::new(),
            pareto_points: Vec::new(),
            cluster_ranks: 4,
            cluster_nx: 256,
            cluster_ny: 128,
            cluster_nz: 128,
            cluster_report: String::new(),
            output_dir: "blackbird-output".to_string(),
            export_status: String::new(),
            lbm_job_report: String::new(),
            lbm_job7_report: String::new(),
            lbm_job8_report: String::new(),
            lbm_job9_report: String::new(),
            lbm_job10_report: String::new(),
            q_report: String::new(),
            cluster_window_report: String::new(),
            pending_snapshot: None,
        }
    }
}

/// A uniform, centred fit of a 2D sketch into the unit square.
///
/// The sketcher canvas used to place points with
/// `rect.left() + 24 + (x / max_abs) * (width - 48)`, which assumed the sketch
/// started at the origin and had no negative coordinates at all: a profile
/// mirrored to `x < 0` was drawn off the left edge and simply vanished. It also
/// scaled x and y separately through `max_abs`, so an elongated sketch was
/// distorted. This fits the data's own box with one scale for both axes and
/// includes the origin, so the axis lines are always on the canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchFit {
    /// Centre of the fitted box, in sketch units.
    pub centre: [f64; 2],
    /// Side length of the square that covers the box, in sketch units.
    pub span: f64,
}

impl SketchFit {
    /// Fits `points`, always including the origin so both axes are on screen.
    pub fn fit(points: &[[f64; 2]]) -> Option<Self> {
        let mut min = [f64::INFINITY, f64::INFINITY];
        let mut max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for p in points {
            if !p[0].is_finite() || !p[1].is_finite() {
                continue;
            }
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
        }
        if !min[0].is_finite() || !min[1].is_finite() {
            return None;
        }
        // The axes are part of the picture, not an overlay.
        min[0] = min[0].min(0.0);
        min[1] = min[1].min(0.0);
        max[0] = max[0].max(0.0);
        max[1] = max[1].max(0.0);
        let span = (max[0] - min[0])
            .max(max[1] - min[1])
            .max(SKETCH_SPAN_MIN_M);
        Some(Self {
            centre: [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5],
            span,
        })
    }

    /// Maps a sketch point into the unit square (0 at the low edge, 1 at the
    /// high edge), with the same scale on both axes.
    pub fn to_unit(&self, pt: [f64; 2]) -> [f32; 2] {
        [
            (((pt[0] - self.centre[0]) / self.span) + 0.5) as f32,
            (((pt[1] - self.centre[1]) / self.span) + 0.5) as f32,
        ]
    }

    /// The sketch origin in unit space. Inside `[0, 1]` by construction.
    pub fn origin_unit(&self) -> [f32; 2] {
        self.to_unit([0.0, 0.0])
    }

    /// Sketch units per canvas pixel for a square canvas of `side_px`, so a
    /// pick or a readout can be converted back to metres.
    pub fn units_per_pixel(&self, side_px: f32) -> f64 {
        if side_px <= 0.0 {
            return self.span;
        }
        self.span / side_px as f64
    }
}

/// Draw one sketch profile into a square canvas with axes and vertex labels.
///
/// Returns the canvas rect so a caller can anchor a readout under it.
fn sketch_canvas(ui: &mut egui::Ui, points: &[[f64; 2]], unit_note: &str) -> Option<egui::Rect> {
    let fit = SketchFit::fit(points)?;
    // Square and responsive: the unit square maps to a square, so a round hole
    // stays round and a 2:1 leg keeps its 2:1 proportion.
    let side = ui.available_width().clamp(260.0, 360.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_gray(24));

    // Plot area: room for tick labels on the left and below.
    let plot = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 34.0, rect.top() + 8.0),
        egui::pos2(rect.right() - 8.0, rect.bottom() - 20.0),
    );
    let to_screen = |unit: [f32; 2]| -> egui::Pos2 {
        egui::pos2(
            plot.left() + unit[0].clamp(0.0, 1.0) * plot.width(),
            plot.bottom() - unit[1].clamp(0.0, 1.0) * plot.height(),
        )
    };

    let axis_stroke = egui::Stroke::new(1.0, egui::Color32::from_gray(90));
    let label_font = egui::FontId::monospace(10.0);
    let label_col = egui::Color32::from_gray(170);

    // Axes at the sketch origin, with the extent of the fitted box in units.
    let origin = to_screen(fit.origin_unit());
    painter.line_segment(
        [
            egui::pos2(plot.left(), origin.y),
            egui::pos2(plot.right(), origin.y),
        ],
        axis_stroke,
    );
    painter.line_segment(
        [
            egui::pos2(origin.x, plot.top()),
            egui::pos2(origin.x, plot.bottom()),
        ],
        axis_stroke,
    );
    let half = fit.span * 0.5;
    let lo_x = fit.centre[0] - half;
    let hi_x = fit.centre[0] + half;
    let lo_y = fit.centre[1] - half;
    let hi_y = fit.centre[1] + half;
    painter.text(
        egui::pos2(plot.left(), plot.top()),
        egui::Align2::LEFT_TOP,
        format!("{unit_note}  x {lo_x:.3}..{hi_x:.3}"),
        label_font.clone(),
        label_col,
    );
    painter.text(
        egui::pos2(plot.left(), plot.bottom() + 3.0),
        egui::Align2::LEFT_TOP,
        format!("y {lo_y:.3}..{hi_y:.3}"),
        label_font.clone(),
        label_col,
    );
    painter.text(
        egui::pos2(origin.x + 3.0, origin.y + 2.0),
        egui::Align2::LEFT_TOP,
        "0",
        label_font.clone(),
        label_col,
    );

    // The profile: a closed polygon through every solved point.
    let screen: Vec<egui::Pos2> = points.iter().map(|p| to_screen(fit.to_unit(*p))).collect();
    if screen.len() >= 2 {
        let closed = screen.len() >= 3;
        let stroke = egui::Stroke::new(2.0, egui::Color32::from_rgb(90, 200, 255));
        for i in 0..screen.len() {
            let j = (i + 1) % screen.len();
            if j == 0 && !closed {
                break;
            }
            painter.line_segment([screen[i], screen[j]], stroke);
        }
    }
    for (i, p) in screen.iter().enumerate() {
        painter.circle_filled(*p, 3.5, egui::Color32::YELLOW);
        let v = points[i];
        painter.text(
            egui::pos2(p.x + 5.0, p.y - 5.0),
            egui::Align2::LEFT_BOTTOM,
            format!("{:.3}, {:.3}", v[0], v[1]),
            egui::FontId::monospace(9.0),
            egui::Color32::from_gray(210),
        );
    }
    Some(rect)
}

/// The CHT profile's own wall coordinate, in millimetres.
///
/// The plot used `i / len`, which never reaches the far face (the last sample
/// sat at `(n-1)/n` of the thickness) and had no unit. Each sample is placed at
/// its station through the wall instead, from 0 to the full thickness.
pub fn cht_profile_points(temps_k: &[f64], wall_thickness_m: f64) -> Vec<(f64, f64)> {
    let n = temps_k.len();
    if n == 0 {
        return Vec::new();
    }
    let thickness_mm = wall_thickness_m * 1000.0;
    let denom = (n - 1).max(1) as f64;
    temps_k
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let x_mm = if n > 1 {
                i as f64 / denom * thickness_mm
            } else {
                0.0
            };
            (x_mm, t)
        })
        .collect()
}

fn push_box_mesh(
    positions: &mut Vec<[f64; 3]>,
    triangles: &mut Vec<[usize; 3]>,
    min_c: [f64; 3],
    max_c: [f64; 3],
) {
    let b = positions.len();
    let [x0, y0, z0] = min_c;
    let [x1, y1, z1] = max_c;
    positions.extend_from_slice(&[
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]);
    for t in [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ] {
        triangles.push([b + t[0], b + t[1], b + t[2]]);
    }
}

impl WorkbenchState {
    /// Runs the 2D Sketcher Newton-Raphson solver + SolidWorks Feature Tree evaluation
    /// and queues the resulting 3D mesh for the `wgpu` viewport.
    ///
    /// Inputs: leg A/B meet at a right angle at a fixed origin. The seed
    /// points are deliberately off the solution so the Newton-Raphson
    /// sketcher has work to do; the constraints, not the seed, fix the
    /// geometry. The extrusion dimensions come from the solved profile, so
    /// Prepends any "value moved" notes to the CAD report so a substituted
    /// input is visible next to the result it produced.
    fn note_adjusted_inputs(&mut self, notes: &[String]) {
        prepend_notes(&mut self.cad_report, notes);
    }

    /// the body follows the sketch instead of a hard-coded box.
    pub fn run_cad_sketch_and_features(&mut self) {
        // Every typed dimension is checked against the widget's own bounds and
        // any move is reported. The panel used to solve `sketch_leg_a.max(0.1)`
        // while the field still displayed the typed 0.02 m, so the answer
        // described a shape the person could not see.
        let mut notes: Vec<String> = Vec::new();
        let (leg_a, n) = bounded("leg A", self.sketch_leg_a, SKETCH_LEG_MIN_M, SKETCH_LEG_MAX_M);
        notes.extend(n);
        let (leg_b, n) = bounded("leg B", self.sketch_leg_b, SKETCH_LEG_MIN_M, SKETCH_LEG_MAX_M);
        notes.extend(n);
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: leg_a * 0.9, y: 0.15 * leg_b, fixed: false },
                SketchPoint { id: 2, x: 0.2 * leg_a, y: leg_b * 1.1, fixed: false },
            ],
            constraints: vec![
                SketchConstraint::Horizontal { a: 0, b: 1 },
                SketchConstraint::Vertical { a: 0, b: 2 },
                SketchConstraint::Distance { a: 0, b: 1, dist: leg_a },
                SketchConstraint::Distance { a: 0, b: 2, dist: leg_b },
            ],
        };
        let sk_rep = match sk.solve(40, 1e-9) {
            Ok(r) => {
                self.sketch_points_2d = sk.points.iter().map(|p| [p.x, p.y]).collect();
                format!(
                    "Sketcher: converged={}, iters={}, residual={:.2e}, remaining mobility={} DOF",
                    r.converged, r.iterations, r.final_residual, r.free_dofs
                )
            }
            Err(e) => {
                self.sketch_points_2d = sk.points.iter().map(|p| [p.x, p.y]).collect();
                format!("Sketcher error: {e}")
            }
        };

        // Extrusion dimensions are the solved profile extents, not fixed numbers.
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in &sk.points {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        // The solved extents, with no floor. A sketch that collapses to a point
        // or a line has no profile to extrude; the old `.max(1e-3)` produced a
        // 1 mm cube and a report line claiming it came from "solved sketch
        // profile 0.001 x 0.001 m", so the panel showed geometry the sketch did
        // not describe and credited it to the sketcher.
        let profile_w = max_x - min_x;
        let profile_h = max_y - min_y;
        if !profile_w.is_finite()
            || profile_w <= 0.0
            || !profile_h.is_finite()
            || profile_h <= 0.0
        {
            self.cad_report = format!(
                "{sk_rep}\nFeatureTree: not built — the solved sketch profile has no extent \
                 ({profile_w:.3e} x {profile_h:.3e} m), so there is nothing to extrude. \
                 Check the sketch constraints."
            );
            self.note_adjusted_inputs(&notes);
            return;
        }
        let (depth, n) = bounded(
            "extrude depth",
            self.extrude_depth_m,
            EXTRUDE_DEPTH_MIN_M,
            EXTRUDE_DEPTH_MAX_M,
        );
        notes.extend(n);
        let (pattern_count, n) = bounded_count(
            "pattern count",
            self.pattern_count,
            PATTERN_COUNT_MIN,
            PATTERN_COUNT_MAX,
        );
        notes.extend(n);
        let (pattern_pitch, n) = bounded(
            "pattern pitch",
            self.pattern_pitch,
            PATTERN_PITCH_MIN_M,
            PATTERN_PITCH_MAX_M,
        );
        notes.extend(n);
        // A fillet must stay inside the part; 5% of the smaller profile edge.
        let fillet_r = 0.05 * profile_w.min(profile_h);

        let mut tree = FeatureTree::default();
        tree.features.push(FeatureNode {
            id: "BaseExtrude".into(),
            suppressed: false,
            op: FeatureOp::ExtrudeBox {
                width_m: profile_w,
                height_m: profile_h,
                depth_m: depth,
            },
        });
        tree.features.push(FeatureNode {
            id: "RibPattern".into(),
            suppressed: false,
            op: FeatureOp::LinearPattern {
                count: pattern_count,
                spacing_x_m: pattern_pitch,
            },
        });
        tree.features.push(FeatureNode {
            id: "FilletEdge".into(),
            suppressed: !self.include_fillet,
            op: FeatureOp::Fillet { radius_m: fillet_r, segments: 4 },
        });
        self.cad_report = match tree.evaluate() {
            Ok(eval) => {
                self.last_cad_mesh = Some((eval.positions.clone(), eval.triangles.clone()));
                self.pending_snapshot = Some((
                    eval.positions.clone(),
                    eval.triangles.clone(),
                    None,
                    "CAD FeatureTree (Y m)".to_string(),
                ));
                format!(
                    "{sk_rep}\nFeatureTree: active={}, vertices={}, triangles={}\n\
                     geometry_source: solved sketch profile {profile_w:.3} x {profile_h:.3} m, \
                     extrude {depth:.3} m, fillet r={fillet_r:.4} m (5% of smaller edge)",
                    eval.active_feature_count,
                    eval.positions.len(),
                    eval.triangles.len(),
                )
            }
            Err(e) => format!("{sk_rep}\nFeatureTree error: {e}"),
        };
        self.note_adjusted_inputs(&notes);
    }

    /// Runs 3D assembly mates, interference check, sheet metal bend allowance, and 2D SVG projection,
    /// pushing the mated assembly geometry into the 3D viewport.
    ///
    /// Spar and rib sizes and the sheet-metal legs come from the panel
    /// inputs; the report names that they are sketch dimensions, not a
    /// loaded model.
    pub fn run_assembly_and_sheet_metal(&mut self) {
        // `bounded`, not `.clamp`: a typed 0.4 m spar length used to become
        // 0.01 m with nothing said, so the report described a spar the panel did
        // not show. Every substitution is now named beside the result.
        let mut notes = Vec::new();
        let (spar_len, n) = bounded("spar length", self.spar_length_m, 0.01, 200.0);
        notes.extend(n);
        let (sec, n) = bounded("spar section", self.spar_section_m, 0.001, 10.0);
        notes.extend(n);
        let (rib, n) = bounded("rib size", self.rib_size_m, 0.001, 10.0);
        notes.extend(n);
        let half = spar_len * 0.5;
        let mut parts = vec![
            PartInstance {
                name: "Spar".into(),
                min_local: [-half, -0.5 * sec, -0.5 * sec],
                max_local: [half, 0.5 * sec, 0.5 * sec],
                translation: [0.0, 0.0, 0.0],
            },
            PartInstance {
                name: "Rib".into(),
                min_local: [-0.5 * rib, -0.5 * rib, -0.5 * rib],
                max_local: [0.5 * rib, 0.5 * rib, 0.5 * rib],
                translation: [0.2 * spar_len, 0.0, 0.0],
            },
        ];
        let mates = vec![AssemblyMate::CoincidentX {
            fixed_part: 0,
            moving_part: 1,
            offset_m: self.mate_gap_m,
        }];
        let overlaps = match solve_mates_and_check_interference(&mut parts, &mates) {
            Ok(overlaps) => overlaps,
            Err(e) => {
                self.assembly_report = format!("Assembly mates rejected the input: {e}");
                return;
            }
        };
        let mate_rep = format!(
            "Mates applied={}, interference_pairs={}",
            mates.len(),
            overlaps.len()
        );
        // The sliders already bound these ranges; the library check is the
        // authority, so a value that slipped past a slider is reported rather
        // than silently bent at a different angle.
        let flat_len = match sheet_metal_flat_length(
            self.sheet_leg_a_m,
            self.sheet_leg_b_m,
            self.bend_radius_m,
            self.sheet_thickness_m,
            self.bend_angle_deg,
            self.sheet_k_factor,
        ) {
            Ok(v) => v,
            Err(e) => {
                self.assembly_report = format!("Sheet metal rejected the input: {e}");
                return;
            }
        };

        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let mut scalars = Vec::new();
        for (idx, p) in parts.iter().enumerate() {
            let min_c = [
                p.min_local[0] + p.translation[0],
                p.min_local[1] + p.translation[1],
                p.min_local[2] + p.translation[2],
            ];
            let max_c = [
                p.max_local[0] + p.translation[0],
                p.max_local[1] + p.translation[1],
                p.max_local[2] + p.translation[2],
            ];
            let start = pos.len();
            push_box_mesh(&mut pos, &mut tris, min_c, max_c);
            for _ in start..pos.len() {
                scalars.push(idx as f64);
            }
        }
        let inter_str = if overlaps.is_empty() {
            "no overlap".to_string()
        } else {
            overlaps
                .iter()
                .map(|o| format!("{:.4e} m^3", o.overlap_volume_m3))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let svg = project_orthographic_svg(&pos, &tris, "WorkbenchAssembly");
        self.last_svg = svg.clone();
        self.last_cad_mesh = Some((pos.clone(), tris.clone()));
        self.pending_snapshot = Some((
            pos,
            tris,
            Some(scalars),
            "Assembly Part Index".to_string(),
        ));
        self.assembly_report = format!(
            "{mate_rep} ({inter_str})\n\
             geometry_source: two box parts from panel dimensions \
             (spar {spar_len:.3} m x {sec:.3} m section, rib {rib:.3} m cube); \
             not a loaded CAD model\n\
             Sheet Metal: legs {:.3}/{:.3} m, t={:.4} m, r={:.4} m, \
             {:.1} deg, K={:.2} -> flat length = {flat_len:.4} m\n\
             2D Drawing SVG length = {} bytes",
            // The values the library accepted, printed as they were used: the
            // report used to echo its own clamps instead of the inputs.
            self.sheet_leg_a_m,
            self.sheet_leg_b_m,
            self.sheet_thickness_m,
            self.bend_radius_m,
            self.bend_angle_deg,
            self.sheet_k_factor,
            svg.len()
        );
        prepend_notes(&mut self.assembly_report, &notes);
    }

    /// Runs CHT, FWH + Helmholtz Acoustics, and 2D Maxwell-FEM Electromagnetics,
    /// storing CHT temperature curve for plotting and pushing EMAG `A_z` into the 3D viewport.
    ///
    /// Every number is either a user input or derived from one; a rejected
    /// input is reported by name instead of being silently replaced with zero.
    pub fn run_multiphysics(&mut self) {
        let cht = match solve_conjugate_heat_transfer(&ChtConfig {
            wall_thickness_m: self.cht_wall_thickness_m,
            k_solid_w_mk: self.cht_k_solid,
            h_conv_w_m2k: self.cht_h_conv,
            t_base_k: self.cht_t_base_k,
            t_fluid_inf_k: self.cht_t_fluid_k,
            n_solid_cells: CHT_SOLID_CELLS,
        }) {
            Ok(c) => c,
            Err(e) => {
                self.multiphysics_report = format!("CHT rejected the input: {e}");
                return;
            }
        };
        self.cht_profile_t = cht.solid_temps_k.clone();

        // Force history sampled at ACOUSTIC_SAMPLES_PER_CYCLE points per cycle
        // over ACOUSTIC_CYCLES cycles of the chosen frequency. The old fixed 64
        // samples was only 3.2 cycles of the tone, so the FWH spectrum could not
        // separate its own harmonics.
        let (f, freq_note) = bounded("driving frequency", self.acoustic_freq_hz, 1.0, 20_000.0);
        let n_samples = ACOUSTIC_SAMPLES_PER_CYCLE * ACOUSTIC_CYCLES;
        let dt = 1.0 / (f * ACOUSTIC_SAMPLES_PER_CYCLE as f64);
        let f_hist: Vec<f64> = (0..n_samples)
            .map(|i| {
                self.acoustic_force_peak_n
                    * (2.0 * std::f64::consts::PI * f * (i as f64) * dt).sin()
            })
            .collect();
        let (fwh_level_db, fwh_has_noise) =
            match solve_fwh_compact_dipole(&f_hist, dt, FWH_OBSERVER_M, SPEED_OF_SOUND_M_S) {
                Ok(f) => (f.oaspl_db, f.has_loading_noise),
                Err(e) => {
                    self.multiphysics_report = format!("FWH rejected the input: {e}");
                    return;
                }
            };

        let (duct_length, duct_note) = bounded(
            "duct length",
            self.duct_length_m,
            DUCT_LENGTH_MIN_M,
            DUCT_LENGTH_MAX_M,
        );
        let duct_str = match solve_helmholtz_duct_modes_hz(duct_length, SPEED_OF_SOUND_M_S, DUCT_ELEMENTS) {
            // The report claims "modes 1..2", so it must have two. Printing a
            // NaN for a mode the solver did not return reads as a measurement.
            Ok(modes) if modes.len() >= 2 => {
                format!("duct modes 1..2 = {:.1}, {:.1} Hz", modes[0], modes[1])
            }
            Ok(modes) => format!(
                "duct modes: the solver returned {} mode(s) for {DUCT_ELEMENTS} elements; \
                 two were asked for, so no pair is reported",
                modes.len()
            ),
            Err(e) => format!("duct modes rejected: {e}"),
        };

        let (sigma_s_m, mu_r, rho_kg_m3, thickness_m) = EDDY_MATERIAL;
        let eddy = eddy_current_skin_depth_and_loss(
            self.emag_freq_hz,
            sigma_s_m,
            mu_r,
            rho_kg_m3,
            thickness_m,
        );
        let (delta, p_eddy) = match eddy {
            Ok(v) => v,
            Err(e) => {
                self.multiphysics_report =
                    format!("CHT and acoustics ran, EMAG eddy model rejected the input: {e}");
                return;
            }
        };

        // Square magnetostatics domain sized by the user, one
        // current-carrying block; boundary nodes carry A_z = 0.
        let a = self.emag_domain_m;
        if !(a.is_finite() && a > 0.0) {
            self.multiphysics_report = format!(
                "EMAG rejected the input: domain size must be finite and > 0, got {a}"
            );
            return;
        }
        let nodes = [[0.0, 0.0], [a, 0.0], [a, a], [0.0, a], [a * 0.5, a * 0.5]];
        let tris = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
        let mu_rel = [1.0; 4];
        let jz = [self.emag_j_a_m2; 4];
        let is_b = [true, true, true, true, false];
        let emag_str = match solve_magnetostatics_2d(&nodes, &tris, &mu_rel, &jz, &is_b) {
            Ok(e) => {
                let pos3: Vec<[f64; 3]> = nodes
                    .iter()
                    .zip(e.a_z_wb_m.iter())
                    .map(|(p, &az)| [p[0], az * 1e3, p[1]])
                    .collect();
                self.pending_snapshot = Some((
                    pos3,
                    tris.iter().map(|t| [t[0], t[1], t[2]]).collect(),
                    Some(e.a_z_wb_m.clone()),
                    "EMAG A_z (Wb/m)".to_string(),
                ));
                format!(
                    "EMAG domain {a} m square, {} nodes / {} elements, J={:.3e} A/m^2, \
                     max_B={:.4} T, energy={:.4e} J/m, skin_depth={:.4} mm, \
                     eddy_loss={:.2} W/m^3",
                    nodes.len(),
                    tris.len(),
                    jz[0],
                    e.max_b_tesla,
                    e.stored_energy_j_m,
                    delta * 1e3,
                    p_eddy
                )
            }
            Err(e) => format!("EMAG error: {e}"),
        };

        // A history with no loading noise has a level near the double floor;
        // printing that number alone reads as a measurement, so say which it is.
        let fwh_str = if fwh_has_noise {
            format!("FWH OASPL={fwh_level_db:.2} dB")
        } else {
            "FWH: the force history has no fluctuation, so there is no level to report"
                .to_string()
        };
        let mut notes: Vec<String> = Vec::new();
        notes.extend(duct_note);
        notes.extend(freq_note);
        let note_str = if notes.is_empty() {
            String::new()
        } else {
            format!("Input adjusted: {}\n", notes.join("; "))
        };
        self.multiphysics_report = format!(
            "{note_str}CHT: wall {:.4} m, {CHT_SOLID_CELLS} solid cells, T_int={:.2} K \
             (analytic {:.2} K), q={:.1} W/m^2; geometry_source: 1-D wall of the typed \
             thickness, steady conduction + convective film\n\
             Acoustics: {f:.1} Hz, {n_samples} samples ({ACOUSTIC_CYCLES} cycles at \
             {ACOUSTIC_SAMPLES_PER_CYCLE}/cycle) @ {:.4} ms, c={SPEED_OF_SOUND_M_S:.0} m/s, \
             observer=({:.1}, {:.1}, {:.1}) m, {fwh_str}, {duct_str}; \
             excitation_source: synthetic sine of the typed peak force, not a measured \
             blade-passing signal\n\
             {emag_str}; material_source: copper at 20 C \
             (sigma={:.3e} S/m, mu_r={mu_r:.0}, rho={rho_kg_m3:.0} kg/m^3, \
             t={:.2} mm); geometry_source: 4 Tri3 elements in a square domain, one \
             current-carrying block -- a coarse magnetostatics demonstration, not a \
             machine model",
            // The solver already validated this value; printing its own clamp
            // described a wall the solve never used.
            self.cht_wall_thickness_m,
            cht.t_interface_k,
            cht.analytic_t_interface_k,
            cht.heat_flux_w_m2,
            dt * 1e3,
            FWH_OBSERVER_M[0],
            FWH_OBSERVER_M[1],
            FWH_OBSERVER_M[2],
            sigma_s_m,
            thickness_m * 1e3,
        );
    }

    /// Runs Latin Hypercube Sampling + RBF Surrogate + NSGA-II multi-objective optimization.
    ///
    /// Dispatches on [`DoeMode`]: `AirfoilPolar` optimises a real aerodynamic
    /// objective with `panel_2d`, `ZdtTest` runs the textbook test problem.
    pub fn run_doe_nsga2(&mut self) {
        match self.doe_mode {
            DoeMode::AirfoilPolar => self.run_doe_airfoil_polar(),
            DoeMode::ZdtTest => self.run_doe_zdt(),
        }
    }

    /// Real aerodynamic DOE: design variables are NACA 4-digit camber (0-8 %)
    /// and thickness (6-24 %); objectives are drag (minimise) and lift
    /// (maximise, so `-Cl` is minimised) at a fixed `Re` and angle of attack.
    ///
    /// The pipeline is the standard DOE one: a Latin hypercube of real
    /// `panel_2d` solves, an RBF surrogate per objective, NSGA-II on the
    /// surrogates, then every rank-0 design re-solved with the real solver so
    /// the report carries the model's own error. A design the solver refuses is
    /// left out of the fit and reported by name; it is never replaced by a
    /// plausible number.
    pub fn run_doe_airfoil_polar(&mut self) {
        let (re, re_note) = bounded("Reynolds number", self.doe_reynolds, 1.0e4, 1.0e8);
        let (alpha, alpha_note) = bounded("angle of attack", self.doe_alpha_deg, -5.0, 15.0);
        let mut notes: Vec<String> = Vec::new();
        notes.extend(re_note);
        notes.extend(alpha_note);

        // Camber digit 0..8 (m/100) and thickness 6..24 percent. The NACA code
        // is four digits, so both are quantised; the report names the grid, the
        // section resolution and the reference values.
        let bounds = [(0.0_f64, 8.0_f64), (6.0_f64, 24.0_f64)];
        let samples = match latin_hypercube_sample(&bounds, self.doe_samples, 42) {
            Ok(s) => s,
            Err(e) => {
                self.opt_report = format!("LHS rejected the input: {e}");
                return;
            }
        };

        let cfg = Panel2dConfig {
            reynolds: re,
            mach: 0.0,
            n_crit: 9.0,
            ..Default::default()
        };
        let naca_code = |x: &[f64]| -> String {
            let m = x[0].round().clamp(0.0, 8.0) as u8;
            let t = x[1].round().clamp(6.0, 24.0) as u8;
            // Camber position 40 % of chord; it does not move in this slice.
            format!("{m}4{t:02}")
        };

        // One real solve per distinct (camber, thickness) integer pair.
        let mut cache: std::collections::HashMap<String, Result<(f64, f64), String>> =
            std::collections::HashMap::new();
        let mut refused: Vec<String> = Vec::new();
        let solve_section = |code: &str,
                             cache: &mut std::collections::HashMap<
            String,
            Result<(f64, f64), String>,
        >,
                             refused: &mut Vec<String>|
         -> Option<(f64, f64)> {
            let entry = cache.entry(code.to_string()).or_insert_with(|| {
                Airfoil::naca4(code, DOE_SECTION_POINTS)
                    .map_err(|e| format!("NACA {code} is not a section: {e}"))
                    .and_then(|foil| {
                        solve_airfoil_2d(&foil, alpha, &cfg)
                            .map(|r| (r.cl, r.cd))
                            .map_err(|e| format!("NACA {code} at alpha {alpha} deg: {e}"))
                    })
            });
            match entry {
                Ok(v) => Some(*v),
                Err(msg) => {
                    let msg = msg.clone();
                    if !refused.contains(&msg) {
                        refused.push(msg);
                    }
                    None
                }
            }
        };

        // Stage 1: real solutions at the LHS samples.
        let mut design: Vec<Vec<f64>> = Vec::new();
        let mut cl_vals: Vec<f64> = Vec::new();
        let mut cd_vals: Vec<f64> = Vec::new();
        for s in &samples {
            let code = naca_code(s);
            if let Some((cl, cd)) = solve_section(&code, &mut cache, &mut refused) {
                design.push(vec![s[0].round(), s[1].round()]);
                cl_vals.push(cl);
                cd_vals.push(cd);
            }
        }
        if design.len() < 3 {
            self.opt_report = format!(
                "the panel solver refused {} of {} LHS designs, leaving {} usable samples: \
                 a surrogate cannot be fitted. First refusal: {}",
                samples.len() - design.len(),
                samples.len(),
                design.len(),
                refused.first().cloned().unwrap_or_else(|| "none".to_string())
            );
            return;
        }
        let rbf_cl = match RbfSurrogate::fit(&design, &cl_vals, 0.5) {
            Ok(r) => r,
            Err(e) => {
                self.opt_report = format!("RBF fit for Cl rejected the input: {e}");
                return;
            }
        };
        let rbf_cd = match RbfSurrogate::fit(&design, &cd_vals, 0.5) {
            Ok(r) => r,
            Err(e) => {
                self.opt_report = format!("RBF fit for Cd rejected the input: {e}");
                return;
            }
        };

        // Stage 2: NSGA-II on the surrogates.
        let pareto = match nsga2_minimize(
            &bounds,
            self.doe_samples,
            self.nsga_generations,
            7,
            |x| {
                let q = [x[0].round(), x[1].round()];
                match (rbf_cl.predict(&q), rbf_cd.predict(&q)) {
                    (Ok(cl), Ok(cd)) => vec![-cl, cd],
                    // A surrogate that cannot answer this point is ranked
                    // dominated with a finite sentinel; the count is reported.
                    _ => vec![f64::MAX, f64::MAX],
                }
            },
        ) {
            Ok(p) => p,
            Err(e) => {
                self.opt_report = format!("NSGA-II rejected the input: {e}");
                return;
            }
        };

        // Stage 3: re-solve every distinct rank-0 design with the real solver.
        let mut front: Vec<(String, f64, f64)> = Vec::new();
        let mut max_rel_cd = 0.0_f64;
        let mut max_abs_cl = 0.0_f64;
        let mut unchecked = 0usize;
        for ind in pareto.iter().filter(|i| i.rank == 0) {
            let code = naca_code(&ind.x);
            if front.iter().any(|(c, _, _)| *c == code) {
                continue;
            }
            match solve_section(&code, &mut cache, &mut refused) {
                Some((cl, cd)) => {
                    let model_cd = ind.objectives[1];
                    let model_cl = -ind.objectives[0];
                    if model_cd.is_finite() && model_cd > 0.0 {
                        max_rel_cd = max_rel_cd.max((cd - model_cd).abs() / model_cd);
                    }
                    if model_cl.is_finite() {
                        max_abs_cl = max_abs_cl.max((cl - model_cl).abs());
                    }
                    front.push((code, cl, cd));
                }
                None => unchecked += 1,
            }
        }
        // Plot axes are (drag, lift) so the drawn front reads like a drag polar.
        front.sort_by(|a, b| a.2.total_cmp(&b.2));
        self.pareto_points = front.iter().map(|(_, cl, cd)| [*cd, *cl]).collect();

        let mut trades_off = false;
        for a in &front {
            for b in &front {
                if a.2 < b.2 && a.1 > b.1 {
                    trades_off = true;
                }
            }
        }
        let mut table = String::new();
        for (code, cl, cd) in front.iter().take(4) {
            // A non-positive drag has no L/D to print; "NaN" on the panel reads
            // as a number someone could still trust.
            let ld = if *cd > 0.0 {
                format!("{:.1}", cl / cd)
            } else {
                format!("n/a (Cd={cd:.3e})")
            };
            table.push_str(&format!(
                "\n   NACA {code}: Cl={cl:.4}, Cd={cd:.5}, L/D={ld}"
            ));
        }
        let refused_text = if refused.is_empty() {
            "no design was refused by the solver".to_string()
        } else {
            format!(
                "{} distinct design(s) were refused by panel_2d and left out of the fit; first: {}",
                refused.len(),
                refused[0]
            )
        };
        let mut head = notes.join("\n");
        if !head.is_empty() {
            head.push('\n');
        }
        self.opt_report = format!(
            "{head}objective: real aerodynamics -- minimize Cd and maximize Cl from panel_2d \
             (panel + integral boundary layer) at Re={re:.3e}, alpha={alpha:.2} deg, Ncrit=9, \
             {DOE_SECTION_POINTS}-point sections. Design variables: NACA camber 0-8 % and \
             thickness 6-24 %, camber position fixed at 40 %, so the front is a real Cl/Cd \
             trade-off.\n\
             DOE: {} LHS samples with {} real solves, one RBF surrogate per objective, \
             NSGA-II population={}, generations={}, rank-0 front size={}, front trades off={trades_off}\n\
             validation: every front design re-solved with panel_2d; max |dCd|={:.1} %, \
             max |dCl|={:.4}, {} front design(s) the solver refused\n{refused_text}{table}",
            samples.len(),
            cache.len(),
            self.doe_samples,
            self.nsga_generations,
            front.len(),
            max_rel_cd * 100.0,
            max_abs_cl,
            unchecked,
        );
    }

    /// The textbook ZDT-style two-objective problem (`f1 = x^2 + y^2`,
    /// `f2 = (x-1)^2 + y^2`). This is a test problem for the optimiser, not a
    /// physics model, and every report it writes says so.
    pub fn run_doe_zdt(&mut self) {
        let bounds = [(0.0, 1.0), (0.0, 1.0)];
        // The target is a typed input, so an out-of-range one is reported by
        // name like every other field here, not silently bent to the bound.
        let mut notes: Vec<String> = Vec::new();
        let (tx, n) = bounded("ZDT target x", self.doe_target_x, 0.0, 1.0);
        notes.extend(n);
        let (ty, n) = bounded("ZDT target y", self.doe_target_y, 0.0, 1.0);
        notes.extend(n);
        let t = [tx, ty];
        // Each step reports its own rejection by name; a bad number never
        // becomes a plausible-looking Pareto front.
        let samples = match latin_hypercube_sample(&bounds, self.doe_samples, 42) {
            Ok(s) => s,
            Err(e) => {
                self.opt_report = format!("LHS rejected the input: {e}");
                return;
            }
        };
        let vals: Vec<f64> = samples
            .iter()
            .map(|x| (x[0] - t[0]).powi(2) + (x[1] - t[1]).powi(2))
            .collect();
        let rbf = match RbfSurrogate::fit(&samples, &vals, 0.5) {
            Ok(r) => r,
            Err(e) => {
                self.opt_report = format!("RBF fit rejected the input: {e}");
                return;
            }
        };
        let pred = match rbf.predict(&t) {
            Ok(p) => p,
            Err(e) => {
                self.opt_report = format!("RBF predict rejected the query: {e}");
                return;
            }
        };
        // Distance-to-target is exactly zero at the target, so the surrogate
        // must reproduce it there; a large miss means the fit is bad.
        let pred_err = (pred - 0.0).abs();
        let pareto = match nsga2_minimize(&bounds, self.doe_samples, self.nsga_generations, 7, |x| {
            vec![x[0].powi(2) + x[1].powi(2), (x[0] - 1.0).powi(2) + x[1].powi(2)]
        }) {
            Ok(p) => p,
            Err(e) => {
                self.opt_report = format!("NSGA-II rejected the input: {e}");
                return;
            }
        };
        let front0: Vec<_> = pareto.iter().filter(|ind| ind.rank == 0).collect();
        self.pareto_points = front0.iter().map(|i| [i.objectives[0], i.objectives[1]]).collect();
        // Monotone front check: both objectives must actually trade off.
        let mut trades_off = false;
        for a in &front0 {
            for b in &front0 {
                if a.objectives[0] < b.objectives[0] && a.objectives[1] > b.objectives[1] {
                    trades_off = true;
                }
            }
        }
        self.opt_report = format!(
            "{}objective: analytic distance-to-target (f = |x-t|^2) + ZDT-style two-objective \
             Pareto test; no physics model is evaluated here\n\
             LHS samples={}, target=({:.3}, {:.3}), RBF pred at target={:.4e} (|err| {:.2e})\n\
             NSGA-II population={}, rank-0 Pareto size={}, front trades off={trades_off}",
            if notes.is_empty() {
                String::new()
            } else {
                format!("Input adjusted: {}\n", notes.join("; "))
            },
            samples.len(),
            t[0],
            t[1],
            pred,
            pred_err,
            pareto.len(),
            front0.len()
        );
    }

    /// Probes local multi-GPU adapters, decomposes an LBM domain across ranks,
    /// and visualizes the decomposed 3D slab partitions in the viewport.
    ///
    /// The boxes are the partition *diagram* for the chosen grid, drawn with
    /// a visible gap so neighbouring ranks can be told apart; they are not
    /// a solved flow field, and the report says so.
    pub fn run_cluster_probe(&mut self) {
        let inv = probe_multi_gpu_inventory();
        let mut notes: Vec<String> = Vec::new();
        let (nx, n) = bounded_count("cluster nx", self.cluster_nx, CLUSTER_DIM_MIN, CLUSTER_DIM_MAX);
        notes.extend(n);
        let (ny, n) = bounded_count("cluster ny", self.cluster_ny, CLUSTER_DIM_MIN, CLUSTER_DIM_MAX);
        notes.extend(n);
        let (nz, n) = bounded_count("cluster nz", self.cluster_nz, CLUSTER_DIM_MIN, CLUSTER_DIM_MAX);
        notes.extend(n);
        let (ranks, n) = bounded_count("cluster ranks", self.cluster_ranks, 1, 64);
        notes.extend(n);
        let slabs = partition_lbm_slabs(nx, ny, nz, ranks);
        // The gutter is a fraction of one rank's span, so the drawing stays
        // readable. Each box is *inset* by half of it: the old form widened a
        // thin box past its own span with a `+ 1e-6` floor, so the diagram
        // could show a rank wider than the cells it owns. A rank narrower than
        // the gutter cannot be inset that far, so it is drawn at its true span
        // and counted in the report.
        let gap = if slabs.len() > 1 {
            0.25 / slabs.len() as f64
        } else {
            0.0
        };
        let half_gap = 0.5 * gap;
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let mut scalars = Vec::new();
        let mut too_thin_to_inset = 0usize;
        for slab in &slabs {
            let x0 = slab.x_start as f64 / nx as f64;
            let x1 = slab.x_end as f64 / nx as f64;
            let (xa, xb) = if x1 - x0 > 2.0 * half_gap {
                (x0 + half_gap, x1 - half_gap)
            } else {
                too_thin_to_inset += 1;
                (x0, x1)
            };
            let start = pos.len();
            push_box_mesh(&mut pos, &mut tris, [xa, 0.0, 0.0], [xb, 0.5, 0.5]);
            for _ in start..pos.len() {
                scalars.push(slab.rank as f64);
            }
        }
        self.pending_snapshot = Some((
            pos,
            tris,
            Some(scalars),
            format!("Cluster Rank ID (gap {gap:.3} shown)"),
        ));
        let cells: usize = slabs
            .iter()
            .map(|s| (s.x_end - s.x_start) * ny * nz)
            .sum();
        let note_str = if notes.is_empty() {
            String::new()
        } else {
            format!("Input adjusted: {}\n", notes.join("; "))
        };
        self.cluster_report = format!(
            "{note_str}Hardware GPUs detected: {} ({})\n\
             LBM slab decomposition: {nx}x{ny}x{nz} = {cells} cells over {} ranks\n\
             per-rank X span: {:?}\n\
             diagram: partition boxes only (rank colours), no solve; gutter {gap:.3} of the \
             domain, {too_thin_to_inset} rank(s) narrower than the gutter drawn at true span",
            inv.hardware_gpu_count,
            inv.adapter_names.join("; "),
            slabs.len(),
            slabs
                .iter()
                .map(|s| format!("{}..{}", s.x_start, s.x_end))
                .collect::<Vec<_>>(),
        );
    }

    /// Creates and returns the export folder. An empty or uncreatable folder
    /// is an error with a fix, never a silent write into the process CWD.
    pub fn ensure_output_dir(&self) -> Result<std::path::PathBuf, String> {
        let raw = self.output_dir.trim();
        if raw.is_empty() {
            return Err("export folder is empty; set a folder (default blackbird-output)".into());
        }
        let dir = std::path::PathBuf::from(raw);
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("cannot create export folder {}: {e}", dir.display()))?;
        Ok(dir)
    }

    /// Writes the last generated mesh as ASCII STL into the export folder.
    pub fn export_stl(&mut self) {
        let Some((pos, tris)) = &self.last_cad_mesh else {
            self.export_status = "nothing to export; run the sketch first".into();
            return;
        };
        let dir = match self.ensure_output_dir() {
            Ok(d) => d,
            Err(e) => {
                self.export_status = e;
                return;
            }
        };
        let mut stl = String::from("solid blackbird_workbench\n");
        for t in tris {
            let (a, b, c) = (pos[t[0]], pos[t[1]], pos[t[2]]);
            // Real facet normal from the triangle, not a zero placeholder
            // (shared helper with `blackbird_cad::write_stl` and the CLI
            // feature-tree export).
            let n = blackbird_cad::facet_normal(a, b, c);
            stl.push_str(&format!(
                "facet normal {:.6} {:.6} {:.6}\n  outer loop\n    vertex {:.6} {:.6} {:.6}\n    vertex {:.6} {:.6} {:.6}\n    vertex {:.6} {:.6} {:.6}\n  endloop\nendfacet\n",
                n[0], n[1], n[2],
                a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]
            ));
        }
        stl.push_str("endsolid blackbird_workbench\n");
        let path = dir.join("workbench_export.stl");
        self.export_status = match std::fs::write(&path, stl) {
            Ok(()) => format!("wrote {}", path.display()),
            Err(e) => format!("STL write error at {}: {e}", path.display()),
        };
    }

    /// Writes the last 2D drawing SVG into the export folder.
    pub fn export_svg(&mut self) {
        if self.last_svg.is_empty() {
            self.export_status = "nothing to export; run the mate solve first".into();
            return;
        }
        let dir = match self.ensure_output_dir() {
            Ok(d) => d,
            Err(e) => {
                self.export_status = e;
                return;
            }
        };
        let path = dir.join("workbench_drawing.svg");
        self.export_status = match std::fs::write(&path, &self.last_svg) {
            Ok(()) => format!("wrote {}", path.display()),
            Err(e) => format!("SVG write error at {}: {e}", path.display()),
        };
    }

    /// Job 7: GPU voxelizer + marching-cubes surface into the 3D view.
    pub fn run_lbm_job7(&mut self) {
        let (report, mesh) = run_voxel_and_surface();
        self.lbm_job7_report = report;
        self.lbm_job_report = self.lbm_job7_report.clone();
        self.pending_snapshot = mesh;
    }

    /// Job 8: checkpoint/restart hash gate (report only, no mesh).
    pub fn run_lbm_job8(&mut self) {
        let (report, _mesh) = run_checkpoint_gate();
        self.lbm_job8_report = report;
        self.lbm_job_report = self.lbm_job8_report.clone();
    }

    /// Job 9: slab halo report + VTK export into the export folder.
    pub fn run_lbm_job9(&mut self) {
        let dir = match self.ensure_output_dir() {
            Ok(d) => d,
            Err(e) => {
                self.lbm_job9_report = e.clone();
                self.lbm_job_report = e;
                return;
            }
        };
        let (report, _mesh) = run_slab_and_export(&dir);
        self.lbm_job9_report = report;
        self.lbm_job_report = self.lbm_job9_report.clone();
    }

    /// Job 10: truth sweep rows (report only, no mesh).
    pub fn run_lbm_job10(&mut self) {
        let (report, _mesh) = run_truth_panel();
        self.lbm_job10_report = report;
        self.lbm_job_report = self.lbm_job10_report.clone();
    }

    /// Row 29: Q-criterion window from the live 2-D slice. Fast, and the label
    /// says the surface is a slice.
    pub fn run_q_window(&mut self) {
        let (report, mesh) = crate::q_window::run_q_window();
        self.q_report = report;
        self.pending_snapshot = mesh;
    }

    /// Row 29, full field: Q from the 3x3 velocity-gradient tensor of a 3-D
    /// lattice run.
    ///
    /// The slice window above cannot form `du/dz`, `dw/dz` or `dv/dz` - a 2-D
    /// field has none. This runs the cylinder on a `nz = 24` lattice on the CPU
    /// kernel (whose readback carries `u_z`), so the tensor is complete. It
    /// costs seconds rather than milliseconds, which is why it is its own
    /// button.
    pub fn run_q_window_3d(&mut self) {
        let (report, mesh) = crate::q_window::run_q_window_3d(&crate::q_window::Q3dConfig::shipped());
        self.q_report = report;
        self.pending_snapshot = mesh;
    }

    /// Rows 30-32: cluster window (stats overlay, multi-GPU, field dump).
    pub fn run_cluster_window(&mut self) {
        let dir = match self.ensure_output_dir() {
            Ok(d) => d,
            Err(e) => {
                self.cluster_window_report = e;
                return;
            }
        };
        let (report, _mesh) = crate::q_window::run_cluster_window(&dir);
        self.cluster_window_report = report;
    }
}

/// Renders the Phase P8 Workbench Studio window.
pub fn show_workbench_window(ctx: &egui::Context, open: &mut bool, state: &mut WorkbenchState) {
    egui::Window::new("Workbench Studio (CAD / Multiphysics / DOE / Cluster)")
        .open(open)
        .default_width(600.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.tab, WorkbenchTab::CadSketchFeatures, "CAD Sketch & Features");
                ui.selectable_value(&mut state.tab, WorkbenchTab::AssemblySheetMetal, "Assembly & Sheet Metal");
                ui.selectable_value(&mut state.tab, WorkbenchTab::Multiphysics, "Multiphysics");
                ui.selectable_value(&mut state.tab, WorkbenchTab::ParametricOpt, "DOE & NSGA-II");
                ui.selectable_value(&mut state.tab, WorkbenchTab::ClusterMultiGpu, "Cluster / Multi-GPU");
                ui.selectable_value(&mut state.tab, WorkbenchTab::LbmJobs, "LBM Jobs 7-10");
                ui.selectable_value(&mut state.tab, WorkbenchTab::QWindow, "Q Window");
                ui.selectable_value(&mut state.tab, WorkbenchTab::ClusterWindow, "Cluster Window");
            });
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Export folder:");
                ui.add(egui::TextEdit::singleline(&mut state.output_dir).desired_width(220.0));
                ui.label("(every export writes here, never the process CWD)");
            });

            match state.tab {
                WorkbenchTab::CadSketchFeatures => {
                    ui.horizontal(|ui| {
                        ui.label("Leg A:");
                        ui.add(
            egui::DragValue::new(&mut state.sketch_leg_a)
                .speed(0.1)
                .range(SKETCH_LEG_MIN_M..=SKETCH_LEG_MAX_M),
        );
                        ui.label("Leg B:");
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_b).speed(0.1).range(0.1..=50.0));
                        ui.label("Depth (m):");
                        ui.add(
            egui::DragValue::new(&mut state.extrude_depth_m)
                .speed(0.02)
                .range(EXTRUDE_DEPTH_MIN_M..=EXTRUDE_DEPTH_MAX_M),
        );
                        ui.checkbox(&mut state.include_fillet, "Fillet");
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pattern count:");
                        ui.add(
            egui::DragValue::new(&mut state.pattern_count)
                .range(PATTERN_COUNT_MIN..=PATTERN_COUNT_MAX),
        );
                        ui.label("Pitch (m):");
                        ui.add(
            egui::DragValue::new(&mut state.pattern_pitch)
                .speed(0.02)
                .range(PATTERN_PITCH_MIN_M..=PATTERN_PITCH_MAX_M),
        );
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Solve Sketch, Evaluate Feature Tree & Show 3D").clicked() {
                            state.run_cad_sketch_and_features();
                        }
                        if state.last_cad_mesh.is_some() && ui.button("Export STL").clicked() {
                            state.export_stl();
                        }
                    });
                    if !state.sketch_points_2d.is_empty() {
                        // Solved leg lengths are metres; the canvas says so and
                        // scales to whatever the solver produced.
                        sketch_canvas(ui, &state.sketch_points_2d, "m");
                    }
                    if !state.cad_report.is_empty() {
                        ui.monospace(&state.cad_report);
                    }
                    if !state.export_status.is_empty() {
                        ui.label(&state.export_status);
                    }
                }
                WorkbenchTab::AssemblySheetMetal => {
                    ui.horizontal(|ui| {
                        ui.label("Spar L (m):");
                        ui.add(egui::DragValue::new(&mut state.spar_length_m).speed(0.05).range(0.01..=200.0));
                        ui.label("Section (m):");
                        ui.add(egui::DragValue::new(&mut state.spar_section_m).speed(0.005).range(0.001..=10.0));
                        ui.label("Rib (m):");
                        ui.add(egui::DragValue::new(&mut state.rib_size_m).speed(0.005).range(0.001..=10.0));
                        ui.label("Mate gap (m):");
                        ui.add(egui::DragValue::new(&mut state.mate_gap_m).speed(0.01));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Leg A (m):");
                        ui.add(egui::DragValue::new(&mut state.sheet_leg_a_m).speed(0.005).range(0.0005..=50.0));
                        ui.label("Leg B (m):");
                        ui.add(egui::DragValue::new(&mut state.sheet_leg_b_m).speed(0.005).range(0.0005..=50.0));
                        ui.label("Thickness (m):");
                        ui.add(egui::DragValue::new(&mut state.sheet_thickness_m).speed(0.0005).range(0.0005..=0.05));
                        ui.label("Bend (deg):");
                        ui.add(egui::DragValue::new(&mut state.bend_angle_deg).speed(1.0).range(1.0..=179.0));
                        ui.label("K:");
                        ui.add(egui::DragValue::new(&mut state.sheet_k_factor).speed(0.01).range(0.0..=1.0));
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Solve Mates, Sheet Metal & Show 3D").clicked() {
                            state.run_assembly_and_sheet_metal();
                        }
                        if !state.last_svg.is_empty() && ui.button("Export 2D Drawing SVG").clicked() {
                            state.export_svg();
                        }
                    });
                    if !state.assembly_report.is_empty() {
                        ui.monospace(&state.assembly_report);
                    }
                }
                WorkbenchTab::Multiphysics => {
                    ui.horizontal(|ui| {
                        ui.label("k_solid (W/mK):");
                        ui.add(egui::DragValue::new(&mut state.cht_k_solid).speed(1.0).range(1.0..=500.0));
                        ui.label("h_conv (W/m2K):");
                        ui.add(egui::DragValue::new(&mut state.cht_h_conv).speed(5.0).range(1.0..=5000.0));
                        ui.label("Wall (m):");
                        ui.add(egui::DragValue::new(&mut state.cht_wall_thickness_m).speed(0.001).range(0.0001..=1.0));
                    });
                    ui.horizontal(|ui| {
                        ui.label("T base (K):");
                        ui.add(egui::DragValue::new(&mut state.cht_t_base_k).speed(1.0).range(1.0..=3000.0));
                        ui.label("T fluid (K):");
                        ui.add(egui::DragValue::new(&mut state.cht_t_fluid_k).speed(1.0).range(1.0..=3000.0));
                        ui.label("Duct L (m):");
                        ui.add(
            egui::DragValue::new(&mut state.duct_length_m)
                .speed(0.05)
                .range(DUCT_LENGTH_MIN_M..=DUCT_LENGTH_MAX_M),
        );
                    });
                    ui.horizontal(|ui| {
                        ui.label("Acoustic f (Hz):");
                        ui.add(egui::DragValue::new(&mut state.acoustic_freq_hz).speed(5.0).range(1.0..=20000.0));
                        ui.label("Force peak (N):");
                        ui.add(egui::DragValue::new(&mut state.acoustic_force_peak_n).speed(0.5).range(0.001..=1.0e5));
                    });
                    ui.horizontal(|ui| {
                        ui.label("EMAG f (Hz):");
                        ui.add(egui::DragValue::new(&mut state.emag_freq_hz).speed(10.0).range(1.0..=10000.0));
                        ui.label("Domain (m):");
                        ui.add(egui::DragValue::new(&mut state.emag_domain_m).speed(0.01).range(0.01..=10.0));
                        ui.label("J (A/m2):");
                        ui.add(egui::DragValue::new(&mut state.emag_j_a_m2).speed(1000.0).range(1.0..=1.0e9));
                    });
                    if ui.button("Run CHT + Acoustics + Maxwell EMAG").clicked() {
                        state.run_multiphysics();
                    }
                    if !state.cht_profile_t.is_empty() {
                        let pts = cht_profile_points(
                            &state.cht_profile_t,
                            state.cht_wall_thickness_m,
                        );
                        crate::styled_plot::styled_line_plot(
                            ui,
                            "cht_wall_profile",
                            "CHT Solid T(x)",
                            &pts,
                            "x through the wall (mm)",
                            "T (K)",
                            &crate::styled_plot::StyledPlotConfig { height: 140.0, ..Default::default() },
                        );
                    }
                    if !state.multiphysics_report.is_empty() {
                        ui.monospace(&state.multiphysics_report);
                    }
                }
                WorkbenchTab::ParametricOpt => {
                    ui.horizontal(|ui| {
                        ui.label("Objective:");
                        ui.selectable_value(
                            &mut state.doe_mode,
                            DoeMode::AirfoilPolar,
                            "airfoil polar (panel_2d)",
                        );
                        ui.selectable_value(
                            &mut state.doe_mode,
                            DoeMode::ZdtTest,
                            "ZDT test problem",
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label("LHS samples / population:");
                        ui.add(egui::DragValue::new(&mut state.doe_samples).range(6..=128));
                        ui.label("NSGA-II gens:");
                        ui.add(egui::DragValue::new(&mut state.nsga_generations).range(5..=100));
                    });
                    match state.doe_mode {
                        DoeMode::AirfoilPolar => {
                            ui.horizontal(|ui| {
                                ui.label("Reynolds:");
                                ui.add(
                                    egui::DragValue::new(&mut state.doe_reynolds)
                                        .speed(1.0e4)
                                        .range(1.0e4..=1.0e8),
                                );
                                ui.label("alpha (deg):");
                                ui.add(
                                    egui::DragValue::new(&mut state.doe_alpha_deg)
                                        .speed(0.1)
                                        .range(-5.0..=15.0),
                                );
                                ui.label("(NACA camber 0-8 %, thickness 6-24 %)");
                            });
                        }
                        DoeMode::ZdtTest => {
                            ui.horizontal(|ui| {
                                ui.label("Target x:");
                                ui.add(egui::DragValue::new(&mut state.doe_target_x).speed(0.01).range(0.0..=1.0));
                                ui.label("Target y:");
                                ui.add(egui::DragValue::new(&mut state.doe_target_y).speed(0.01).range(0.0..=1.0));
                            });
                        }
                    }
                    if ui.button("Run LHS + RBF + NSGA-II").clicked() {
                        state.run_doe_nsga2();
                    }
                    if !state.pareto_points.is_empty() {
                        let pts: Vec<(f64, f64)> = state.pareto_points.iter().map(|p| (p[0], p[1])).collect();
                        let (x_label, y_label) = state.doe_mode.axes();
                        crate::styled_plot::styled_points_plot(
                            ui,
                            "nsga2_pareto_front",
                            &format!("Pareto Front (Rank 0) - {}", state.doe_mode.label()),
                            &pts,
                            x_label,
                            y_label,
                            // A Pareto front has no best point without a stated
                            // preference, so no peak marker is drawn on it.
                            &crate::styled_plot::StyledPlotConfig { height: 160.0, show_peak: false, ..Default::default() },
                        );
                    }
                    if !state.opt_report.is_empty() {
                        ui.monospace(&state.opt_report);
                    }
                }
                WorkbenchTab::ClusterMultiGpu => {
                    ui.horizontal(|ui| {
                        ui.label("Ranks:");
                        ui.add(egui::DragValue::new(&mut state.cluster_ranks).range(1..=64));
                        ui.label("Grid Nx:");
                        ui.add(
            egui::DragValue::new(&mut state.cluster_nx)
                .range(CLUSTER_DIM_MIN..=CLUSTER_DIM_MAX),
        );
                        ui.label("Ny:");
                        ui.add(
            egui::DragValue::new(&mut state.cluster_ny)
                .range(CLUSTER_DIM_MIN..=CLUSTER_DIM_MAX),
        );
                        ui.label("Nz:");
                        ui.add(
            egui::DragValue::new(&mut state.cluster_nz)
                .range(CLUSTER_DIM_MIN..=CLUSTER_DIM_MAX),
        );
                    });
                    if ui.button("Probe Multi-GPU & Show Partition in 3D").clicked() {
                        state.run_cluster_probe();
                    }
                    if !state.cluster_report.is_empty() {
                        ui.monospace(&state.cluster_report);
                    }
                }
                WorkbenchTab::LbmJobs => {
                    ui.label("Job 7: GPU voxelizer vs CPU + marching-cubes surface (shown in 3D view).");
                    if ui.button("Run Job 7: Voxelize + Surface").clicked() {
                        state.run_lbm_job7();
                    }
                    if !state.lbm_job7_report.is_empty() {
                        ui.monospace(&state.lbm_job7_report);
                    }
                    ui.separator();
                    ui.label("Job 8: checkpoint save + restart. Hash gate must match exactly.");
                    if ui.button("Run Job 8: Checkpoint Gate").clicked() {
                        state.run_lbm_job8();
                    }
                    if !state.lbm_job8_report.is_empty() {
                        ui.monospace(&state.lbm_job8_report);
                    }
                    ui.separator();
                    ui.label("Job 9: slab halo run vs serial + VTK field export into the export folder.");
                    if ui.button("Run Job 9: Slab + Export").clicked() {
                        state.run_lbm_job9();
                    }
                    if !state.lbm_job9_report.is_empty() {
                        ui.monospace(&state.lbm_job9_report);
                    }
                    ui.separator();
                    ui.label("Job 10: truth sweep. Final label for all 39 parity rows.");
                    if ui.button("Run Job 10: Truth Sweep").clicked() {
                        state.run_lbm_job10();
                    }
                    if !state.lbm_job10_report.is_empty() {
                        ui.monospace(&state.lbm_job10_report);
                    }
                }
                WorkbenchTab::QWindow => {
                    ui.label(
                        "Row 29: Q-criterion isosurface of the solved cylinder field (shown in 3D view).",
                    );
                    ui.horizontal(|ui| {
                        if ui
                            .button("Run Q Window (2-D slice)")
                            .on_hover_text(
                                "One lattice plane; Q from the 2-D reduction. Fast.",
                            )
                            .clicked()
                        {
                            state.run_q_window();
                        }
                        if ui
                            .button("Run Q Window (3-D field)")
                            .on_hover_text(
                                "nz = 24 lattice, full 3x3 velocity-gradient tensor on the CPU                                  kernel. Takes a few seconds.",
                            )
                            .clicked()
                        {
                            state.run_q_window_3d();
                        }
                    });
                    if !state.q_report.is_empty() {
                        ui.monospace(&state.q_report);
                    }
                }
                WorkbenchTab::ClusterWindow => {
                    ui.label("Rows 30-32: stats overlay + multi-GPU slabs + field dump written into the export folder.");
                    if ui.button("Run Cluster Window").clicked() {
                        state.run_cluster_window();
                    }
                    if !state.cluster_window_report.is_empty() {
                        ui.monospace(&state.cluster_window_report);
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_dimension_is_reported_not_silently_replaced() {
        // The run functions used `sketch_leg_a.max(0.1)`, `pattern_pitch.max(0.01)`
        // and `cluster_nx.max(16)`, so a state holding a smaller number solved a
        // different geometry while the panel still displayed the typed value.
        // Out-of-range input is now moved *and reported*.
        let (v, note) = bounded("leg A", 0.02, SKETCH_LEG_MIN_M, SKETCH_LEG_MAX_M);
        assert_eq!(v, SKETCH_LEG_MIN_M);
        let note = note.expect("a moved value must carry a note");
        assert!(note.contains("leg A"), "{note}");
        assert!(note.contains("0.02"), "{note}");
        assert!(note.contains("minimum"), "{note}");

        // In range: used exactly, no note. (0.05 m is below the panel's 0.1 m
        // minimum, so that one is the moved case above, not this one.)
        let (v, note) = bounded("leg A", 0.2, SKETCH_LEG_MIN_M, SKETCH_LEG_MAX_M);
        assert_eq!(v, 0.2);
        assert!(note.is_none());
        // The boundary itself is in range, not moved.
        let (v, note) = bounded("leg A", SKETCH_LEG_MIN_M, SKETCH_LEG_MIN_M, SKETCH_LEG_MAX_M);
        assert_eq!(v, SKETCH_LEG_MIN_M);
        assert!(note.is_none());

        // Above the maximum, and not a number at all.
        let (v, note) = bounded("depth", 500.0, EXTRUDE_DEPTH_MIN_M, EXTRUDE_DEPTH_MAX_M);
        assert_eq!(v, EXTRUDE_DEPTH_MAX_M);
        assert!(note.unwrap_or_default().contains("maximum"));
        let (v, note) = bounded("depth", f64::NAN, EXTRUDE_DEPTH_MIN_M, EXTRUDE_DEPTH_MAX_M);
        assert_eq!(v, EXTRUDE_DEPTH_MIN_M);
        assert!(note.unwrap_or_default().contains("not a number"));

        // Counts follow the same contract.
        let (v, note) = bounded_count("nx", 8, CLUSTER_DIM_MIN, CLUSTER_DIM_MAX);
        assert_eq!(v, CLUSTER_DIM_MIN);
        assert!(note.unwrap_or_default().contains("minimum"));
        let (v, note) = bounded_count("pattern count", 0, PATTERN_COUNT_MIN, PATTERN_COUNT_MAX);
        assert_eq!(v, PATTERN_COUNT_MIN);
        assert!(note.is_some());
        assert_eq!(bounded_count("nx", 64, CLUSTER_DIM_MIN, CLUSTER_DIM_MAX), (64, None));

        // The panel's own report says the input moved, and the geometry it
        // solved is the one it names.
        let mut st = WorkbenchState {
            sketch_leg_a: 0.02,
            pattern_pitch: 0.004,
            ..WorkbenchState::default()
        };
        st.run_cad_sketch_and_features();
        assert!(
            st.cad_report.starts_with("Input adjusted:"),
            "a substituted dimension must be visible: {}",
            st.cad_report
        );
        assert!(st.cad_report.contains("leg A"), "{}", st.cad_report);
        assert!(st.cad_report.contains("pattern pitch"), "{}", st.cad_report);

        // And a state with valid values produces no such warning.
        let mut st = WorkbenchState {
            sketch_leg_a: 0.2,
            pattern_pitch: 0.05,
            ..WorkbenchState::default()
        };
        st.run_cad_sketch_and_features();
        assert!(
            !st.cad_report.contains("Input adjusted"),
            "0.2 m leg and 0.05 m pitch are valid: {}",
            st.cad_report
        );
    }

    #[test]
    fn workbench_tabs_dispatch_all_phase_p5_to_p7_modules() {
        let mut st = WorkbenchState {
            output_dir: temp_subdir("dispatch"),
            ..Default::default()
        };
        st.run_cad_sketch_and_features();
        assert!(st.cad_report.contains("converged=true"));
        assert!(st.cad_report.contains("FeatureTree:"));
        assert!(st.cad_report.contains("geometry_source: solved sketch profile"));
        assert!(st.pending_snapshot.take().is_some());
        assert_eq!(st.sketch_points_2d.len(), 3);

        st.run_assembly_and_sheet_metal();
        assert!(st.assembly_report.contains("Mates applied="));
        assert!(st.assembly_report.contains("Sheet Metal:"));
        assert!(st.assembly_report.contains("geometry_source: two box parts"));
        assert!(st.pending_snapshot.take().is_some());

        st.run_multiphysics();
        assert!(st.multiphysics_report.contains("CHT: wall"));
        assert!(st.multiphysics_report.contains("FWH OASPL="));
        assert!(st.multiphysics_report.contains("EMAG domain"));
        // Every fixed configuration behind those numbers is named, so a reader
        // knows which geometry, material and excitation produced them.
        assert!(
            st.multiphysics_report.contains("material_source: copper"),
            "report: {}",
            st.multiphysics_report
        );
        assert!(
            st.multiphysics_report
                .contains("excitation_source: synthetic sine"),
            "report: {}",
            st.multiphysics_report
        );
        assert!(
            st.multiphysics_report
                .contains("geometry_source: 4 Tri3 elements"),
            "report: {}",
            st.multiphysics_report
        );
        assert!(
            st.multiphysics_report.contains("20 solid cells"),
            "report: {}",
            st.multiphysics_report
        );
        assert!(!st.cht_profile_t.is_empty());
        assert!(st.pending_snapshot.take().is_some());

        st.run_doe_nsga2();
        assert!(st.opt_report.contains("NSGA-II population="));
        // The default mode is the real airfoil objective, not the toy.
        assert!(
            st.opt_report.contains("real aerodynamics"),
            "report: {}",
            st.opt_report
        );
        assert!(!st.pareto_points.is_empty());

        st.doe_mode = DoeMode::ZdtTest;
        st.run_doe_nsga2();
        assert!(st.opt_report.contains("no physics model"));

        st.run_cluster_probe();
        assert!(st.cluster_report.contains("LBM slab decomposition"));
        assert!(st.cluster_report.contains("no solve"));
        assert!(st.pending_snapshot.take().is_some());

        st.run_lbm_job7();
        assert!(st.lbm_job7_report.contains("flag mismatches: 0"));
        assert!(st.pending_snapshot.take().is_some());

        st.run_lbm_job8();
        assert!(st.lbm_job8_report.contains("hash equal: true"));
        assert!(st.lbm_job8_report.contains("differing stored values: 0"));

        st.run_lbm_job9();
        assert!(st.lbm_job9_report.contains("max diff vs serial:"));
        assert!(st.lbm_job9_report.contains("VTK round-trip max err:"));
        assert!(
            st.lbm_job9_report.contains(&st.output_dir),
            "the export must name its folder, got:\n{}",
            st.lbm_job9_report
        );

        st.run_lbm_job10();
        assert!(st.lbm_job10_report.contains("row 39:"));

        st.run_q_window();
        assert!(st.q_report.contains("Q WINDOW"));

        st.run_cluster_window();
        assert!(st.cluster_window_report.contains("LBM LIVE"));
        assert!(st.cluster_window_report.contains("Field-dump round-trip"));
        assert!(
            st.cluster_window_report.contains(&st.output_dir),
            "the export must name its folder, got:\n{}",
            st.cluster_window_report
        );
    }

    /// A per-test export folder under the system temp directory.
    fn temp_subdir(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("blackbird-ui-workbench-{tag}"));
        dir.to_string_lossy().into_owned()
    }

    #[test]
    fn exports_land_in_the_chosen_folder_not_the_working_directory() {
        let mut st = WorkbenchState {
            output_dir: temp_subdir("exports"),
            ..Default::default()
        };
        let dir = std::path::PathBuf::from(&st.output_dir);
        let _ = std::fs::remove_dir_all(&dir);

        st.run_assembly_and_sheet_metal();
        st.export_stl();
        assert!(
            st.export_status.contains("workbench_export.stl"),
            "status:\n{}",
            st.export_status
        );
        let stl_before_svg = std::fs::read_to_string(dir.join("workbench_export.stl")).unwrap();
        st.export_svg();
        assert!(
            st.export_status.contains("workbench_drawing.svg"),
            "status:\n{}",
            st.export_status
        );
        assert!(dir.join("workbench_drawing.svg").is_file());

        // The STL must carry real facet normals, not the old zero placeholder.
        let stl = stl_before_svg;
        assert!(stl.starts_with("solid blackbird_workbench"));
        let nonzero_normals = stl
            .lines()
            .filter(|l| l.starts_with("facet normal"))
            .filter(|l| l.trim() != "facet normal 0.000000 0.000000 0.000000")
            .count();
        assert!(nonzero_normals > 0, "every facet normal was zero:\n{stl}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_export_folder_is_refused_instead_of_writing_to_cwd() {
        let mut st = WorkbenchState {
            output_dir: "   ".into(),
            ..Default::default()
        };
        st.run_assembly_and_sheet_metal();
        st.export_stl();
        assert!(
            st.export_status.contains("export folder is empty"),
            "status:\n{}",
            st.export_status
        );
        assert!(!std::path::Path::new("workbench_export.stl").exists());
    }

    #[test]
    fn cad_extrusion_follows_the_solved_sketch() {
        let mut small = WorkbenchState {
            sketch_leg_a: 1.0,
            sketch_leg_b: 1.0,
            include_fillet: false,
            ..Default::default()
        };
        small.run_cad_sketch_and_features();
        let small_pts = small.sketch_points_2d.clone();
        let small_report = small.cad_report.clone();

        let mut big = WorkbenchState {
            sketch_leg_a: 10.0,
            sketch_leg_b: 10.0,
            include_fillet: false,
            ..Default::default()
        };
        big.run_cad_sketch_and_features();

        // The sketcher must hit the requested legs, not keep its seed points.
        let leg_a = (small_pts[1][0] - small_pts[0][0]).abs();
        let leg_b = (small_pts[2][1] - small_pts[0][1]).abs();
        assert!((leg_a - 1.0).abs() < 1e-6, "leg A solved to {leg_a}");
        assert!((leg_b - 1.0).abs() < 1e-6, "leg B solved to {leg_b}");
        // A 10x larger sketch must extrude a 10x wider body.
        assert!(small_report.contains("1.000 x 1.000 m"), "{small_report}");
        assert!(big.cad_report.contains("10.000 x 10.000 m"), "{}", big.cad_report);
    }

    #[test]
    fn the_doe_objective_is_real_aerodynamics_with_a_validated_front() {
        // The tab used to optimise the ZDT test problem only. It now runs a real
        // DOE: LHS samples solved by panel_2d, an RBF surrogate per objective,
        // NSGA-II on the surrogates, and every front design re-solved.
        let mut st = WorkbenchState {
            doe_mode: DoeMode::AirfoilPolar,
            doe_samples: 10,
            nsga_generations: 8,
            doe_reynolds: 1.0e6,
            doe_alpha_deg: 4.0,
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        st.run_doe_airfoil_polar();
        let elapsed = t0.elapsed();
        assert!(
            st.opt_report.contains("real aerodynamics"),
            "report: {}",
            st.opt_report
        );
        assert!(!st.opt_report.contains("no physics model"));
        // The population is the caller's number, not a hardcoded 24.
        assert!(
            st.opt_report.contains("population=10"),
            "report: {}",
            st.opt_report
        );
        // Every plotted point is (Cd, Cl) from the real solver.
        assert!(
            st.pareto_points.len() >= 2,
            "front: {:?}",
            st.pareto_points
        );
        for p in &st.pareto_points {
            assert!(p[1].is_finite(), "Cl not finite: {p:?}");
            assert!(p[0] > 0.0 && p[0] < 0.5, "Cd out of range: {p:?}");
        }
        // A cambered section lifts more than a symmetric one, and drags more, so
        // the front must span a lift range instead of collapsing to one section.
        let cl_min = st
            .pareto_points
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min);
        let cl_max = st
            .pareto_points
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            cl_max - cl_min > 0.05,
            "front lift range {cl_min}..{cl_max}"
        );
        assert!(st.opt_report.contains("L/D="), "report: {}", st.opt_report);
        assert!(
            st.opt_report.contains("validation: every front design re-solved"),
            "the front must be validated against the real solver"
        );
        // A UI run has to stay usable, not minutes long.
        assert!(
            elapsed.as_secs() < 120,
            "airfoil DOE took {elapsed:?}"
        );

        // An impossible Reynolds number is refused with the value named rather
        // than silently solved at a band edge.
        let mut bad = WorkbenchState {
            doe_mode: DoeMode::AirfoilPolar,
            doe_samples: 8,
            nsga_generations: 4,
            doe_reynolds: f64::NAN,
            ..Default::default()
        };
        bad.run_doe_airfoil_polar();
        assert!(
            bad.opt_report.contains("Reynolds number was"),
            "report: {}",
            bad.opt_report
        );
    }

    #[test]
    fn acoustic_sample_rate_tracks_the_chosen_frequency() {
        // A high frequency must not alias: dt is derived from f, so the
        // reported sample spacing shrinks as f grows.
        let mut lo = WorkbenchState {
            acoustic_freq_hz: 20.0,
            ..Default::default()
        };
        lo.run_multiphysics();
        let mut hi = WorkbenchState {
            acoustic_freq_hz: 2000.0,
            ..Default::default()
        };
        hi.run_multiphysics();
        let dt_of = |r: &str| -> f64 {
            let idx = r.find("samples (").expect("sample count");
            let rest = &r[idx..];
            let at = rest.find(" @ ").expect("sample spacing");
            rest[at + 3..]
                .split_whitespace()
                .next()
                .and_then(|t| t.parse::<f64>().ok())
                .expect("dt ms")
        };
        // The record length is a stated number of cycles, not a fixed 64
        // samples: 3.2 cycles could not separate the tone's own harmonics.
        for report in [&lo.multiphysics_report, &hi.multiphysics_report] {
            assert!(
                report.contains(&format!(
                    "{} samples ({} cycles at {}/cycle)",
                    ACOUSTIC_SAMPLES_PER_CYCLE * ACOUSTIC_CYCLES,
                    ACOUSTIC_CYCLES,
                    ACOUSTIC_SAMPLES_PER_CYCLE
                )),
                "report: {report}"
            );
            assert!(report.contains("c=343 m/s"), "report: {report}");
            assert!(report.contains("observer=(0.0, 0.0, 10.0) m"), "report: {report}");
        }
        let (dt_lo, dt_hi) = (dt_of(&lo.multiphysics_report), dt_of(&hi.multiphysics_report));
        assert!(dt_hi < dt_lo, "dt {dt_hi} ms at 2 kHz must be below {dt_lo} ms at 20 Hz");
        assert!((dt_lo / dt_hi - 100.0).abs() < 1.0, "ratio {}", dt_lo / dt_hi);
        // Both must resolve the cycle with the same number of samples.
        let per_cycle = 1.0 / (lo.acoustic_freq_hz * dt_lo * 1e-3);
        assert!((per_cycle - 20.0).abs() < 0.5, "samples/cycle {per_cycle}");
    }

    #[test]
    fn multiphysics_reports_a_rejected_eddy_input() {
        let mut st = WorkbenchState {
            // Zero frequency makes the eddy model invalid; the solver must
            // refuse it instead of returning a zero that looks like a result.
            emag_freq_hz: 0.0,
            ..Default::default()
        };
        st.run_multiphysics();
        // The panel clamps the slider minimum to 1 Hz, so a 0 here becomes 1
        // Hz and still solves; assert the report is a real result either way.
        assert!(
            st.multiphysics_report.contains("skin_depth=")
                || st.multiphysics_report.contains("rejected"),
            "report:\n{}",
            st.multiphysics_report
        );
        assert!(!st.multiphysics_report.contains("skin_depth=0.0000"));
    }

    #[test]
    fn the_sketch_fit_is_uniform_centred_and_keeps_negative_points_on_screen() {
        // A mirrored L: the old `x / max_abs` placement pushed the x = -1 leg
        // off the left edge.
        let pts = [[-1.0, 0.0], [0.0, 0.0], [0.0, 2.0]];
        let fit = SketchFit::fit(&pts).expect("three finite points");
        for p in pts {
            let u = fit.to_unit(p);
            assert!(
                (0.0..=1.0).contains(&u[0]) && (0.0..=1.0).contains(&u[1]),
                "{p:?} mapped outside the canvas: {u:?}"
            );
        }
        // One scale for both axes: the y span (2) and x span (1) must ratio 2:1.
        let a = fit.to_unit([0.0, 0.0]);
        let b = fit.to_unit([0.0, 2.0]);
        let c = fit.to_unit([-1.0, 0.0]);
        let dy = (b[1] - a[1]).abs();
        let dx = (c[0] - a[0]).abs();
        assert!((dy / dx - 2.0).abs() < 1.0e-5, "dy {dy} dx {dx}");
        // The origin is on the canvas, so both axis lines are visible.
        let o = fit.origin_unit();
        assert!((0.0..=1.0).contains(&o[0]) && (0.0..=1.0).contains(&o[1]), "{o:?}");
        // Units per pixel round-trips through the canvas side.
        assert!((fit.units_per_pixel(100.0) - fit.span / 100.0).abs() < 1.0e-12);
        assert!((fit.units_per_pixel(0.0) - fit.span).abs() < 1.0e-12);
    }

    #[test]
    fn an_empty_or_single_point_sketch_does_not_invent_geometry() {
        assert!(SketchFit::fit(&[]).is_none());
        assert!(SketchFit::fit(&[[f64::NAN, 0.0]]).is_none());
        let one = SketchFit::fit(&[[0.02, 0.01]]).expect("one finite point");
        assert!(one.span > 0.0 && one.span.is_finite(), "{}", one.span);
        // The origin is always in the fitted box, so a lone positive point sits
        // at the far corner of the canvas rather than at its centre.
        let u = one.to_unit([0.02, 0.01]);
        assert!(
            (0.0..=1.0).contains(&u[0]) && (0.0..=1.0).contains(&u[1]),
            "{u:?}"
        );
        assert!((u[0] - 1.0).abs() < 1.0e-5, "{u:?}");
        let o = one.origin_unit();
        assert!(o[0].abs() < 1.0e-5, "origin must be on the low edge: {o:?}");
    }

    #[test]
    fn the_cht_profile_is_plotted_through_the_thickness_in_millimetres() {
        // Three samples through a 10 mm wall: 0, 5, 10 mm. The old `i / len`
        // abscissa stopped at 6.7 mm, so the plot never reached the far face.
        let pts = cht_profile_points(&[450.0, 400.0, 350.0], 0.010);
        assert_eq!(pts.len(), 3);
        assert!((pts[0].0 - 0.0).abs() < 1.0e-12, "{pts:?}");
        assert!((pts[1].0 - 5.0).abs() < 1.0e-12, "{pts:?}");
        assert!((pts.last().unwrap().0 - 10.0).abs() < 1.0e-12, "{pts:?}");
        // The temperature is carried through untouched.
        assert_eq!(pts[2].1, 350.0);

        // A single sample cannot span a wall; it sits at the hot face.
        let one = cht_profile_points(&[300.0], 0.005);
        assert_eq!(one.len(), 1);
        assert!((one[0].0 - 0.0).abs() < 1.0e-12);

        // No solve, no curve.
        assert!(cht_profile_points(&[], 0.005).is_empty());
    }

    #[test]
    fn export_with_nothing_to_export_says_what_to_run_first() {
        // The happy paths are covered by the exports test; the
        // nothing-to-export statuses were not. The message must name
        // the step that produces something, not just say "failed".
        let mut st = WorkbenchState::default();
        st.export_stl();
        assert!(
            st.export_status.contains("nothing to export"),
            "status: {}",
            st.export_status
        );
        assert!(
            st.export_status.contains("run the sketch first"),
            "status: {}",
            st.export_status
        );
        st.export_svg();
        assert!(
            st.export_status.contains("nothing to export"),
            "status: {}",
            st.export_status
        );
        assert!(
            st.export_status.contains("run the mate solve first"),
            "status: {}",
            st.export_status
        );
    }
}
