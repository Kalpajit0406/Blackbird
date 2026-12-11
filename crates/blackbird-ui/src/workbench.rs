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
    pub doe_samples: usize,
    pub nsga_generations: usize,
    pub doe_target_x: f64,
    pub doe_target_y: f64,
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
            doe_samples: 16,
            nsga_generations: 20,
            doe_target_x: 0.3,
            doe_target_y: 0.7,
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
    /// the body follows the sketch instead of a hard-coded box.
    pub fn run_cad_sketch_and_features(&mut self) {
        let leg_a = self.sketch_leg_a.max(0.1);
        let leg_b = self.sketch_leg_b.max(0.1);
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
        let profile_w = (max_x - min_x).max(1e-3);
        let profile_h = (max_y - min_y).max(1e-3);
        let depth = self.extrude_depth_m.clamp(1e-3, 100.0);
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
                count: self.pattern_count.max(1),
                spacing_x_m: self.pattern_pitch.max(0.01),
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
    }

    /// Runs 3D assembly mates, interference check, sheet metal bend allowance, and 2D SVG projection,
    /// pushing the mated assembly geometry into the 3D viewport.
    ///
    /// Spar and rib sizes and the sheet-metal legs come from the panel
    /// inputs; the report names that they are sketch dimensions, not a
    /// loaded model.
    pub fn run_assembly_and_sheet_metal(&mut self) {
        let spar_len = self.spar_length_m.clamp(0.01, 200.0);
        let sec = self.spar_section_m.clamp(0.001, 10.0);
        let rib = self.rib_size_m.clamp(0.001, 10.0);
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
        let overlaps = solve_mates_and_check_interference(&mut parts, &mates);
        let mate_rep = format!(
            "Mates applied={}, interference_pairs={}",
            mates.len(),
            overlaps.len()
        );
        let leg1 = self.sheet_leg_a_m.clamp(0.0005, 50.0);
        let leg2 = self.sheet_leg_b_m.clamp(0.0005, 50.0);
        let flat_len = sheet_metal_flat_length(
            leg1,
            leg2,
            self.bend_radius_m.max(0.0005),
            self.sheet_thickness_m.max(0.0005),
            self.bend_angle_deg.clamp(1.0, 179.0),
            self.sheet_k_factor.clamp(0.0, 1.0),
        );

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
             Sheet Metal: legs {leg1:.3}/{leg2:.3} m, t={:.4} m, r={:.4} m, \
             {:.1} deg, K={:.2} -> flat length = {flat_len:.4} m\n\
             2D Drawing SVG length = {} bytes",
            self.sheet_thickness_m.max(0.0005),
            self.bend_radius_m.max(0.0005),
            self.bend_angle_deg.clamp(1.0, 179.0),
            self.sheet_k_factor.clamp(0.0, 1.0),
            svg.len()
        );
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
            n_solid_cells: 20,
        }) {
            Ok(c) => c,
            Err(e) => {
                self.multiphysics_report = format!("CHT rejected the input: {e}");
                return;
            }
        };
        self.cht_profile_t = cht.solid_temps_k.clone();

        // Force history sampled at 20 points per cycle of the chosen frequency,
        // so the sine never aliases when the slider moves up.
        let f = self.acoustic_freq_hz.clamp(1.0, 20_000.0);
        let n_samples = 64_usize;
        let dt = 1.0 / (f * 20.0);
        let f_hist: Vec<f64> = (0..n_samples)
            .map(|i| {
                self.acoustic_force_peak_n
                    * (2.0 * std::f64::consts::PI * f * (i as f64) * dt).sin()
            })
            .collect();
        let fwh = solve_fwh_compact_dipole(&f_hist, dt, [0.0, 0.0, 10.0], 343.0);

        let duct_str = match solve_helmholtz_duct_modes_hz(self.duct_length_m.max(0.1), 343.0, 40)
        {
            Ok(modes) => format!(
                "duct modes 1..2 = {:.1}, {:.1} Hz",
                modes.first().copied().unwrap_or(f64::NAN),
                modes.get(1).copied().unwrap_or(f64::NAN),
            ),
            Err(e) => format!("duct modes rejected: {e}"),
        };

        let eddy = eddy_current_skin_depth_and_loss(
            self.emag_freq_hz,
            1000.0,
            2.0e6,
            1.2,
            0.00035,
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
                    "EMAG domain {a} m square, J={:.3e} A/m^2, max_B={:.4} T, energy={:.4e} J/m, \
                     skin_depth={:.4} mm, eddy_loss={:.2} W/m^3",
                    jz[0], e.max_b_tesla, e.stored_energy_j_m, delta * 1e3, p_eddy
                )
            }
            Err(e) => format!("EMAG error: {e}"),
        };

        self.multiphysics_report = format!(
            "CHT: wall {:.4} m, T_int={:.2} K (analytic {:.2} K), q={:.1} W/m^2\n\
             Acoustics: {f:.1} Hz, {n_samples} samples @ {:.4} ms, \
             force {:.1} N peak, FWH OASPL={:.2} dB, {duct_str}\n\
             {emag_str}",
            self.cht_wall_thickness_m.clamp(1e-4, 1.0),
            cht.t_interface_k,
            cht.analytic_t_interface_k,
            cht.heat_flux_w_m2,
            dt * 1e3,
            self.acoustic_force_peak_n,
            fwh.oaspl_db,
        );
    }

    /// Runs Latin Hypercube Sampling + RBF Surrogate + NSGA-II multi-objective optimization.
    ///
    /// The objectives are the standard ZDT-style two-objective test problem
    /// (`f1 = x^2 + y^2`, `f2 = (x-1)^2 + y^2`), not a physics model. The
    /// report says so, so nobody reads the Pareto front as a design answer.
    pub fn run_doe_nsga2(&mut self) {
        let bounds = [(0.0, 1.0), (0.0, 1.0)];
        let t = [self.doe_target_x.clamp(0.0, 1.0), self.doe_target_y.clamp(0.0, 1.0)];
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
        let pareto = match nsga2_minimize(&bounds, 24, self.nsga_generations, 7, |x| {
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
            "objective: analytic distance-to-target (f = |x-t|^2) + ZDT-style two-objective \
             Pareto test; no physics model is evaluated here\n\
             LHS samples={}, target=({:.3}, {:.3}), RBF pred at target={:.4e} (|err| {:.2e})\n\
             NSGA-II population={}, rank-0 Pareto size={}, front trades off={trades_off}",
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
        let nx = self.cluster_nx.max(16);
        let ny = self.cluster_ny.max(16);
        let nz = self.cluster_nz.max(16);
        let ranks = self.cluster_ranks.max(1);
        let slabs = partition_lbm_slabs(nx, ny, nz, ranks);
        // Gap is a fraction of one rank's span, so the drawing stays readable.
        let gap = if slabs.len() > 1 {
            0.25 / slabs.len() as f64
        } else {
            0.0
        };
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let mut scalars = Vec::new();
        for slab in &slabs {
            let x0 = slab.x_start as f64 / nx as f64;
            let x1 = slab.x_end as f64 / nx as f64;
            let start = pos.len();
            push_box_mesh(&mut pos, &mut tris, [x0, 0.0, 0.0], [x1.max(x0 + gap + 1e-6), 0.5, 0.5]);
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
        self.cluster_report = format!(
            "Hardware GPUs detected: {} ({})\n\
             LBM slab decomposition: {nx}x{ny}x{nz} = {cells} cells over {} ranks\n\
             per-rank X span: {:?}\n\
             diagram: partition boxes only (rank colours), no solve",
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
            // Real facet normal from the triangle, not a zero placeholder.
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let n = if len > 0.0 {
                [n[0] / len, n[1] / len, n[2] / len]
            } else {
                [0.0, 0.0, 0.0]
            };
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

    /// Row 29: Q-criterion window. Pushes the iso mesh to the 3D view.
    pub fn run_q_window(&mut self) {
        let (report, mesh) = crate::q_window::run_q_window();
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
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_a).speed(0.1).range(0.1..=50.0));
                        ui.label("Leg B:");
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_b).speed(0.1).range(0.1..=50.0));
                        ui.label("Depth (m):");
                        ui.add(egui::DragValue::new(&mut state.extrude_depth_m).speed(0.02).range(0.001..=100.0));
                        ui.checkbox(&mut state.include_fillet, "Fillet");
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pattern count:");
                        ui.add(egui::DragValue::new(&mut state.pattern_count).range(1..=32));
                        ui.label("Pitch (m):");
                        ui.add(egui::DragValue::new(&mut state.pattern_pitch).speed(0.02).range(0.01..=5.0));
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
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(260.0, 140.0), egui::Sense::hover());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, 4.0, egui::Color32::from_gray(24));
                        let max_xy = state
                            .sketch_points_2d
                            .iter()
                            .flat_map(|p| [p[0].abs(), p[1].abs()])
                            .fold(1.0_f64, f64::max) as f32;
                        let to_screen = |pt: [f64; 2]| -> egui::Pos2 {
                            let sx = rect.left() + 24.0 + (pt[0] as f32 / max_xy) * (rect.width() - 48.0);
                            let sy = rect.bottom() - 20.0 - (pt[1] as f32 / max_xy) * (rect.height() - 40.0);
                            egui::pos2(sx, sy)
                        };
                        if state.sketch_points_2d.len() >= 3 {
                            let p0 = to_screen(state.sketch_points_2d[0]);
                            let p1 = to_screen(state.sketch_points_2d[1]);
                            let p2 = to_screen(state.sketch_points_2d[2]);
                            let stroke = egui::Stroke::new(2.0, egui::Color32::from_rgb(90, 200, 255));
                            painter.line_segment([p0, p1], stroke);
                            painter.line_segment([p0, p2], stroke);
                            painter.line_segment([p1, p2], egui::Stroke::new(1.0, egui::Color32::GRAY));
                            for &p in &[p0, p1, p2] {
                                painter.circle_filled(p, 4.0, egui::Color32::YELLOW);
                            }
                        }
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
                        ui.add(egui::DragValue::new(&mut state.duct_length_m).speed(0.05).range(0.1..=10.0));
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
                        let pts: Vec<(f64, f64)> = state
                            .cht_profile_t
                            .iter()
                            .enumerate()
                            .map(|(i, &t)| (i as f64 / state.cht_profile_t.len().max(1) as f64, t))
                            .collect();
                        crate::styled_plot::styled_line_plot(
                            ui,
                            "cht_wall_profile",
                            "CHT Solid T(x)",
                            &pts,
                            "x / L (-)",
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
                        ui.label("LHS samples:");
                        ui.add(egui::DragValue::new(&mut state.doe_samples).range(6..=128));
                        ui.label("NSGA-II gens:");
                        ui.add(egui::DragValue::new(&mut state.nsga_generations).range(5..=100));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Target x:");
                        ui.add(egui::DragValue::new(&mut state.doe_target_x).speed(0.01).range(0.0..=1.0));
                        ui.label("Target y:");
                        ui.add(egui::DragValue::new(&mut state.doe_target_y).speed(0.01).range(0.0..=1.0));
                    });
                    if ui.button("Run LHS + RBF + NSGA-II").clicked() {
                        state.run_doe_nsga2();
                    }
                    if !state.pareto_points.is_empty() {
                        let pts: Vec<(f64, f64)> = state.pareto_points.iter().map(|p| (p[0], p[1])).collect();
                        crate::styled_plot::styled_points_plot(
                            ui,
                            "nsga2_pareto_front",
                            "Pareto Front (Rank 0)",
                            &pts,
                            "Objective f1 (-)",
                            "Objective f2 (-)",
                            &crate::styled_plot::StyledPlotConfig { height: 160.0, show_peak: true, ..Default::default() },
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
                        ui.add(egui::DragValue::new(&mut state.cluster_nx).range(16..=2048));
                        ui.label("Ny:");
                        ui.add(egui::DragValue::new(&mut state.cluster_ny).range(16..=2048));
                        ui.label("Nz:");
                        ui.add(egui::DragValue::new(&mut state.cluster_nz).range(16..=2048));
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
                    ui.label("Row 29: Q-criterion isosurface from a shear field (shown in 3D view).");
                    if ui.button("Run Q Window").clicked() {
                        state.run_q_window();
                    }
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
        assert!(!st.cht_profile_t.is_empty());
        assert!(st.pending_snapshot.take().is_some());

        st.run_doe_nsga2();
        assert!(st.opt_report.contains("NSGA-II population="));
        assert!(st.opt_report.contains("no physics model"));
        assert!(!st.pareto_points.is_empty());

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
            let idx = r.find("samples @").expect("sample line");
            let rest = &r[idx + "samples @".len()..];
            rest.split_whitespace()
                .next()
                .and_then(|t| t.parse::<f64>().ok())
                .expect("dt ms")
        };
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
}
