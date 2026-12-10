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
use egui_plot::{Line, Plot, PlotPoints, Points};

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
    pub pattern_count: usize,
    pub pattern_pitch: f64,
    pub include_fillet: bool,
    pub cad_report: String,
    pub sketch_points_2d: Vec<[f64; 2]>,
    pub last_cad_mesh: Option<TriangleMeshData>,
    // Assembly & Sheet Metal inputs
    pub mate_gap_m: f64,
    pub sheet_thickness_m: f64,
    pub bend_radius_m: f64,
    pub bend_angle_deg: f64,
    pub assembly_report: String,
    pub last_svg: String,
    // Multiphysics inputs
    pub cht_k_solid: f64,
    pub cht_h_conv: f64,
    pub duct_length_m: f64,
    pub emag_freq_hz: f64,
    pub multiphysics_report: String,
    pub cht_profile_t: Vec<f64>,
    // DOE & NSGA-II inputs
    pub doe_samples: usize,
    pub nsga_generations: usize,
    pub opt_report: String,
    pub pareto_points: Vec<[f64; 2]>,
    // Cluster / Multi-GPU inputs
    pub cluster_ranks: usize,
    pub cluster_nx: usize,
    pub cluster_report: String,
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
            pattern_count: 4,
            pattern_pitch: 0.25,
            include_fillet: true,
            cad_report: String::new(),
            sketch_points_2d: Vec::new(),
            last_cad_mesh: None,
            mate_gap_m: 0.0,
            sheet_thickness_m: 0.002,
            bend_radius_m: 0.004,
            bend_angle_deg: 90.0,
            assembly_report: String::new(),
            last_svg: String::new(),
            cht_k_solid: 160.0,
            cht_h_conv: 450.0,
            duct_length_m: 1.0,
            emag_freq_hz: 400.0,
            multiphysics_report: String::new(),
            cht_profile_t: Vec::new(),
            doe_samples: 16,
            nsga_generations: 20,
            opt_report: String::new(),
            pareto_points: Vec::new(),
            cluster_ranks: 4,
            cluster_nx: 256,
            cluster_report: String::new(),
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
    pub fn run_cad_sketch_and_features(&mut self) {
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint { id: 0, x: 0.0, y: 0.0, fixed: true },
                SketchPoint { id: 1, x: self.sketch_leg_a * 0.9, y: 0.15, fixed: false },
                SketchPoint { id: 2, x: 0.2, y: self.sketch_leg_b * 1.1, fixed: false },
            ],
            constraints: vec![
                SketchConstraint::Horizontal { a: 0, b: 1 },
                SketchConstraint::Vertical { a: 0, b: 2 },
                SketchConstraint::Distance { a: 0, b: 1, dist: self.sketch_leg_a.max(0.1) },
                SketchConstraint::Distance { a: 0, b: 2, dist: self.sketch_leg_b.max(0.1) },
            ],
        };
        let sk_rep = match sk.solve(40, 1e-9) {
            Ok(r) => {
                self.sketch_points_2d = sk.points.iter().map(|p| [p.x, p.y]).collect();
                format!(
                    "Sketcher: converged={}, iters={}, residual={:.2e}, free_dofs={}",
                    r.converged, r.iterations, r.final_residual, r.free_dofs
                )
            }
            Err(e) => format!("Sketcher error: {e}"),
        };

        let mut tree = FeatureTree::default();
        tree.features.push(FeatureNode {
            id: "BaseExtrude".into(),
            suppressed: false,
            op: FeatureOp::ExtrudeBox {
                width_m: (self.sketch_leg_a * 0.25).max(0.2),
                height_m: (self.sketch_leg_b * 0.1).max(0.1),
                depth_m: 0.5,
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
            op: FeatureOp::Fillet { radius_m: 0.01 },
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
                    "{sk_rep}\nFeatureTree: active={}, vertices={}, triangles={}",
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
    pub fn run_assembly_and_sheet_metal(&mut self) {
        let mut parts = vec![
            PartInstance {
                name: "Spar".into(),
                min_local: [-0.5, -0.1, -0.1],
                max_local: [0.5, 0.1, 0.1],
                translation: [0.0, 0.0, 0.0],
            },
            PartInstance {
                name: "Rib".into(),
                min_local: [-0.1, -0.1, -0.1],
                max_local: [0.1, 0.1, 0.1],
                translation: [0.2, 0.0, 0.0],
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
        let flat_len = sheet_metal_flat_length(
            0.1,
            0.1,
            self.bend_radius_m.max(0.0005),
            self.sheet_thickness_m.max(0.0005),
            self.bend_angle_deg.clamp(1.0, 179.0),
            0.4,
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
            "{mate_rep}\nSheet Metal flat length = {:.4} m\n2D Drawing SVG length = {} bytes",
            flat_len,
            svg.len()
        );
    }

    /// Runs CHT, FWH + Helmholtz Acoustics, and 2D Maxwell-FEM Electromagnetics,
    /// storing CHT temperature curve for plotting and pushing EMAG `A_z` into the 3D viewport.
    pub fn run_multiphysics(&mut self) {
        let cht = solve_conjugate_heat_transfer(&ChtConfig {
            wall_thickness_m: 0.01,
            k_solid_w_mk: self.cht_k_solid.max(1.0),
            h_conv_w_m2k: self.cht_h_conv.max(1.0),
            t_base_k: 450.0,
            t_fluid_inf_k: 300.0,
            n_solid_cells: 20,
        });
        self.cht_profile_t = cht.solid_temps_k.clone();

        let f_hist: Vec<f64> = (0..64)
            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin())
            .collect();
        let fwh = solve_fwh_compact_dipole(&f_hist, 1e-3, [0.0, 0.0, 10.0], 343.0);
        let duct_modes = solve_helmholtz_duct_modes_hz(self.duct_length_m.max(0.1), 343.0, 40);

        let (delta, p_eddy) = eddy_current_skin_depth_and_loss(
            self.emag_freq_hz.max(1.0),
            1000.0,
            2.0e6,
            1.2,
            0.00035,
        );
        let nodes = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5], [0.25, 0.25]];
        let tris = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
        let mu_rel = [1.0; 4];
        let jz = [1.0e6; 4];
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
                    "EMAG max_B={:.4} T, energy={:.4e} J/m, skin_depth={:.4} mm, eddy_loss={:.2} W/m^3",
                    e.max_b_tesla,
                    e.stored_energy_j_m,
                    delta * 1e3,
                    p_eddy
                )
            }
            Err(e) => format!("EMAG error: {e}"),
        };

        self.multiphysics_report = format!(
            "CHT: T_int={:.2} K (analytic {:.2} K), q={:.1} W/m^2\n\
             Acoustics: FWH OASPL={:.2} dB, duct modes 1..2 = {:.1}, {:.1} Hz\n\
             {emag_str}",
            cht.t_interface_k,
            cht.analytic_t_interface_k,
            cht.heat_flux_w_m2,
            fwh.oaspl_db,
            duct_modes.first().copied().unwrap_or(0.0),
            duct_modes.get(1).copied().unwrap_or(0.0),
        );
    }

    /// Runs Latin Hypercube Sampling + RBF Surrogate + NSGA-II multi-objective optimization.
    pub fn run_doe_nsga2(&mut self) {
        let bounds = [(0.0, 1.0), (0.0, 1.0)];
        let samples = latin_hypercube_sample(&bounds, self.doe_samples.max(6), 42);
        let vals: Vec<f64> = samples
            .iter()
            .map(|x| (x[0] - 0.3).powi(2) + (x[1] - 0.7).powi(2))
            .collect();
        let rbf = RbfSurrogate::fit(&samples, &vals, 0.5);
        let pred = rbf.predict(&[0.3, 0.7]);
        let pareto = nsga2_minimize(&bounds, 24, self.nsga_generations.max(5), 7, |x| {
            vec![x[0].powi(2) + x[1].powi(2), (x[0] - 1.0).powi(2) + x[1].powi(2)]
        });
        let front0: Vec<_> = pareto.iter().filter(|ind| ind.rank == 0).collect();
        self.pareto_points = front0.iter().map(|i| [i.objectives[0], i.objectives[1]]).collect();
        self.opt_report = format!(
            "LHS samples={}, RBF pred at optimum={:.4e}\nNSGA-II population={}, rank-0 Pareto size={}",
            samples.len(),
            pred,
            pareto.len(),
            front0.len()
        );
    }

    /// Probes local multi-GPU adapters, decomposes an LBM domain across ranks,
    /// and visualizes the decomposed 3D slab partitions in the viewport.
    pub fn run_cluster_probe(&mut self) {
        let inv = probe_multi_gpu_inventory();
        let nx = self.cluster_nx.max(16);
        let slabs = partition_lbm_slabs(nx, 128, 128, self.cluster_ranks.max(1));
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let mut scalars = Vec::new();
        for slab in &slabs {
            let x0 = slab.x_start as f64 / nx as f64;
            let x1 = slab.x_end as f64 / nx as f64 - 0.01;
            let start = pos.len();
            push_box_mesh(&mut pos, &mut tris, [x0, 0.0, 0.0], [x1.max(x0 + 0.02), 0.5, 0.5]);
            for _ in start..pos.len() {
                scalars.push(slab.rank as f64);
            }
        }
        self.pending_snapshot = Some((
            pos,
            tris,
            Some(scalars),
            "Cluster Rank ID".to_string(),
        ));
        self.cluster_report = format!(
            "Hardware GPUs detected: {} ({})\nLBM slab decomposition ({} ranks): first slab x={}..{}",
            inv.hardware_gpu_count,
            inv.adapter_names.join("; "),
            slabs.len(),
            slabs.first().map(|s| s.x_start).unwrap_or(0),
            slabs.first().map(|s| s.x_end).unwrap_or(0),
        );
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

    /// Job 9: slab halo report + VTK export (report only, no mesh).
    pub fn run_lbm_job9(&mut self) {
        let (report, _mesh) = run_slab_and_export();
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

    /// Rows 30-32: cluster window (stats overlay, multi-GPU, CGNS).
    pub fn run_cluster_window(&mut self) {
        let (report, _mesh) = crate::q_window::run_cluster_window();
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

            match state.tab {
                WorkbenchTab::CadSketchFeatures => {
                    ui.horizontal(|ui| {
                        ui.label("Leg A:");
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_a).speed(0.1).range(0.1..=50.0));
                        ui.label("Leg B:");
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_b).speed(0.1).range(0.1..=50.0));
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
                            if let Some((pos, tris)) = &state.last_cad_mesh {
                                let mut stl = String::from("solid blackbird_workbench\n");
                                for t in tris {
                                    let (a, b, c) = (pos[t[0]], pos[t[1]], pos[t[2]]);
                                    stl.push_str(&format!(
                                        "facet normal 0 0 0\n  outer loop\n    vertex {} {} {}\n    vertex {} {} {}\n    vertex {} {} {}\n  endloop\nendfacet\n",
                                        a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]
                                    ));
                                }
                                stl.push_str("endsolid blackbird_workbench\n");
                                match std::fs::write("workbench_export.stl", stl) {
                                    Ok(()) => state.export_status = "Wrote workbench_export.stl".into(),
                                    Err(e) => state.export_status = format!("STL write error: {e}"),
                                }
                            }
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
                        ui.label("Mate gap (m):");
                        ui.add(egui::DragValue::new(&mut state.mate_gap_m).speed(0.01));
                        ui.label("Thickness (m):");
                        ui.add(egui::DragValue::new(&mut state.sheet_thickness_m).speed(0.0005).range(0.0005..=0.05));
                        ui.label("Bend angle (deg):");
                        ui.add(egui::DragValue::new(&mut state.bend_angle_deg).speed(1.0).range(1.0..=179.0));
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Solve Mates, Sheet Metal & Show 3D").clicked() {
                            state.run_assembly_and_sheet_metal();
                        }
                        if !state.last_svg.is_empty() && ui.button("Export 2D Drawing SVG").clicked() {
                            match std::fs::write("workbench_drawing.svg", &state.last_svg) {
                                Ok(()) => state.export_status = "Wrote workbench_drawing.svg".into(),
                                Err(e) => state.export_status = format!("SVG write error: {e}"),
                            }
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
                    });
                    ui.horizontal(|ui| {
                        ui.label("Duct L (m):");
                        ui.add(egui::DragValue::new(&mut state.duct_length_m).speed(0.05).range(0.1..=10.0));
                        ui.label("EMAG freq (Hz):");
                        ui.add(egui::DragValue::new(&mut state.emag_freq_hz).speed(10.0).range(1.0..=10000.0));
                    });
                    if ui.button("Run CHT + Acoustics + Maxwell EMAG").clicked() {
                        state.run_multiphysics();
                    }
                    if !state.cht_profile_t.is_empty() {
                        let pts: PlotPoints = state
                            .cht_profile_t
                            .iter()
                            .enumerate()
                            .map(|(i, &t)| [i as f64 / state.cht_profile_t.len().max(1) as f64, t])
                            .collect();
                        Plot::new("cht_wall_profile")
                            .height(140.0)
                            .x_axis_label("x / L")
                            .y_axis_label("T (K)")
                            .show(ui, |plot_ui| {
                                plot_ui.line(Line::new("CHT Solid T(x)", pts));
                            });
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
                    if ui.button("Run LHS + RBF + NSGA-II").clicked() {
                        state.run_doe_nsga2();
                    }
                    if !state.pareto_points.is_empty() {
                        let pts: PlotPoints = state.pareto_points.iter().copied().collect();
                        Plot::new("nsga2_pareto_front")
                            .height(160.0)
                            .x_axis_label("Objective f1")
                            .y_axis_label("Objective f2")
                            .show(ui, |plot_ui| {
                                plot_ui.points(Points::new("Pareto Front (Rank 0)", pts).radius(4.0));
                            });
                    }
                    if !state.opt_report.is_empty() {
                        ui.monospace(&state.opt_report);
                    }
                }
                WorkbenchTab::ClusterMultiGpu => {
                    ui.horizontal(|ui| {
                        ui.label("Ranks:");
                        ui.add(egui::DragValue::new(&mut state.cluster_ranks).range(1..=64));
                        ui.label("LBM Nx:");
                        ui.add(egui::DragValue::new(&mut state.cluster_nx).range(16..=2048));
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
                    ui.label("Job 9: slab halo run vs serial + VTK field export to job9_field.vtk.");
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
                    ui.label("Rows 30-32: stats overlay + multi-GPU slabs + CGNS ADF export.");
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
        let mut st = WorkbenchState::default();
        st.run_cad_sketch_and_features();
        assert!(st.cad_report.contains("converged=true"));
        assert!(st.cad_report.contains("FeatureTree:"));
        assert!(st.pending_snapshot.take().is_some());
        assert_eq!(st.sketch_points_2d.len(), 3);

        st.run_assembly_and_sheet_metal();
        assert!(st.assembly_report.contains("Mates applied="));
        assert!(st.assembly_report.contains("Sheet Metal flat length"));
        assert!(st.pending_snapshot.take().is_some());

        st.run_multiphysics();
        assert!(st.multiphysics_report.contains("CHT: T_int="));
        assert!(st.multiphysics_report.contains("Acoustics: FWH OASPL="));
        assert!(st.multiphysics_report.contains("EMAG max_B="));
        assert!(!st.cht_profile_t.is_empty());
        assert!(st.pending_snapshot.take().is_some());

        st.run_doe_nsga2();
        assert!(st.opt_report.contains("NSGA-II population="));
        assert!(!st.pareto_points.is_empty());

        st.run_cluster_probe();
        assert!(st.cluster_report.contains("LBM slab decomposition"));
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

        st.run_lbm_job10();
        assert!(st.lbm_job10_report.contains("row 39:"));

        st.run_q_window();
        assert!(st.q_report.contains("Q WINDOW"));

        st.run_cluster_window();
        assert!(st.cluster_window_report.contains("LBM LIVE"));
        assert!(st.cluster_window_report.contains("CGNS round-trip"));
    }
}
