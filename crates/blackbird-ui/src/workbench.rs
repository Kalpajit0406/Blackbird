//! Phase P8: Unified ANSYS Workbench + SolidWorks UI Studio panel.
//! Thin UI adapter: holds user parameters & display summaries only,
//! delegating all CAD, Multiphysics, DOE/Optimization, and Cluster math
//! to `blackbird-cad`, `blackbird-solvers`, `blackbird-emag`, `blackbird-opt`,
//! and `blackbird-cluster`.

use blackbird_cad::feature_tree::{FeatureNode, FeatureOp, FeatureTree};
use blackbird_cad::mates::{
    AssemblyMate, PartInstance, project_orthographic_svg, sheet_metal_flat_length,
    solve_mates_and_check_interference,
};
use blackbird_cad::sketch::{Sketch2d, SketchConstraint, SketchPoint};
use blackbird_cluster::{partition_lbm_slabs, probe_multi_gpu_inventory};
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
}

#[derive(Debug, Clone)]
pub struct WorkbenchState {
    pub tab: WorkbenchTab,
    // CAD Sketch & Feature Tree inputs
    pub sketch_leg_a: f64,
    pub sketch_leg_b: f64,
    pub pattern_count: usize,
    pub pattern_pitch: f64,
    pub cad_report: String,
    // Assembly & Sheet Metal inputs
    pub mate_gap_m: f64,
    pub sheet_thickness_m: f64,
    pub bend_radius_m: f64,
    pub bend_angle_deg: f64,
    pub assembly_report: String,
    // Multiphysics inputs
    pub cht_k_solid: f64,
    pub cht_h_conv: f64,
    pub duct_length_m: f64,
    pub emag_freq_hz: f64,
    pub multiphysics_report: String,
    // DOE & NSGA-II inputs
    pub doe_samples: usize,
    pub nsga_generations: usize,
    pub opt_report: String,
    // Cluster / Multi-GPU inputs
    pub cluster_ranks: usize,
    pub cluster_nx: usize,
    pub cluster_report: String,
}

impl Default for WorkbenchState {
    fn default() -> Self {
        Self {
            tab: WorkbenchTab::CadSketchFeatures,
            sketch_leg_a: 3.0,
            sketch_leg_b: 4.0,
            pattern_count: 4,
            pattern_pitch: 0.25,
            cad_report: String::new(),
            mate_gap_m: 0.0,
            sheet_thickness_m: 0.002,
            bend_radius_m: 0.004,
            bend_angle_deg: 90.0,
            assembly_report: String::new(),
            cht_k_solid: 160.0,
            cht_h_conv: 450.0,
            duct_length_m: 1.0,
            emag_freq_hz: 400.0,
            multiphysics_report: String::new(),
            doe_samples: 16,
            nsga_generations: 20,
            opt_report: String::new(),
            cluster_ranks: 4,
            cluster_nx: 256,
            cluster_report: String::new(),
        }
    }
}

impl WorkbenchState {
    /// Runs the 2D Sketcher Newton-Raphson solver + SolidWorks Feature Tree evaluation.
    pub fn run_cad_sketch_and_features(&mut self) {
        let mut sk = Sketch2d {
            points: vec![
                SketchPoint {
                    id: 0,
                    x: 0.0,
                    y: 0.0,
                    fixed: true,
                },
                SketchPoint {
                    id: 1,
                    x: self.sketch_leg_a * 0.9,
                    y: 0.15,
                    fixed: false,
                },
                SketchPoint {
                    id: 2,
                    x: 0.2,
                    y: self.sketch_leg_b * 1.1,
                    fixed: false,
                },
            ],
            constraints: vec![
                SketchConstraint::Horizontal { a: 0, b: 1 },
                SketchConstraint::Vertical { a: 0, b: 2 },
                SketchConstraint::Distance {
                    a: 0,
                    b: 1,
                    dist: self.sketch_leg_a.max(0.1),
                },
                SketchConstraint::Distance {
                    a: 0,
                    b: 2,
                    dist: self.sketch_leg_b.max(0.1),
                },
            ],
        };
        let sk_rep = match sk.solve(40, 1e-9) {
            Ok(r) => format!(
                "Sketcher: converged={}, iters={}, residual={:.2e}, free_dofs={}",
                r.converged, r.iterations, r.final_residual, r.free_dofs
            ),
            Err(e) => format!("Sketcher error: {e}"),
        };

        let mut tree = FeatureTree::default();
        tree.features.push(FeatureNode {
            id: "BaseExtrude".into(),
            suppressed: false,
            op: FeatureOp::ExtrudeBox {
                width_m: 1.0,
                height_m: 0.2,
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
            suppressed: false,
            op: FeatureOp::Fillet { radius_m: 0.01 },
        });
        self.cad_report = match tree.evaluate() {
            Ok(eval) => format!(
                "{sk_rep}\nFeatureTree: active={}, vertices={}, triangles={}",
                eval.active_feature_count,
                eval.positions.len(),
                eval.triangles.len(),
            ),
            Err(e) => format!("{sk_rep}\nFeatureTree error: {e}"),
        };
    }

    /// Runs 3D assembly mates, interference check, sheet metal bend allowance, and 2D SVG projection.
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
        let demo_pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.2]];
        let demo_tri = [[0, 1, 2]];
        let svg = project_orthographic_svg(&demo_pos, &demo_tri, "WorkbenchBracket");
        self.assembly_report = format!(
            "{mate_rep}\nSheet Metal flat length = {:.4} m\n2D Drawing SVG length = {} bytes",
            flat_len,
            svg.len()
        );
    }

    /// Runs CHT, FWH + Helmholtz Acoustics, and 2D Maxwell-FEM Electromagnetics.
    pub fn run_multiphysics(&mut self) {
        let cht = solve_conjugate_heat_transfer(&ChtConfig {
            wall_thickness_m: 0.01,
            k_solid_w_mk: self.cht_k_solid.max(1.0),
            h_conv_w_m2k: self.cht_h_conv.max(1.0),
            t_base_k: 450.0,
            t_fluid_inf_k: 300.0,
            n_solid_cells: 20,
        });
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
        let nodes = [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1], [0.05, 0.05]];
        let tris = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
        let mu_rel = [1.0; 4];
        let jz = [1.0e6; 4];
        let is_b = [true, true, true, true, false];
        let emag_str = match solve_magnetostatics_2d(&nodes, &tris, &mu_rel, &jz, &is_b) {
            Ok(e) => format!(
                "EMAG max_B={:.4} T, energy={:.4e} J/m, skin_depth={:.4} mm, eddy_loss={:.2} W/m^3",
                e.max_b_tesla,
                e.stored_energy_j_m,
                delta * 1e3,
                p_eddy
            ),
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
        let front0 = pareto.iter().filter(|ind| ind.rank == 0).count();
        self.opt_report = format!(
            "LHS samples={}, RBF pred at optimum={:.4e}\nNSGA-II population={}, rank-0 Pareto size={}",
            samples.len(),
            pred,
            pareto.len(),
            front0
        );
    }

    /// Probes local multi-GPU adapters and decomposes an LBM domain across ranks.
    pub fn run_cluster_probe(&mut self) {
        let inv = probe_multi_gpu_inventory();
        let slabs = partition_lbm_slabs(self.cluster_nx.max(16), 128, 128, self.cluster_ranks.max(1));
        self.cluster_report = format!(
            "Hardware GPUs detected: {} ({})\nLBM slab decomposition ({} ranks): first slab x={}..{}",
            inv.hardware_gpu_count,
            inv.adapter_names.join("; "),
            slabs.len(),
            slabs.first().map(|s| s.x_start).unwrap_or(0),
            slabs.first().map(|s| s.x_end).unwrap_or(0),
        );
    }
}

/// Renders the Phase P8 Workbench Studio window.
pub fn show_workbench_window(ctx: &egui::Context, open: &mut bool, state: &mut WorkbenchState) {
    egui::Window::new("Workbench Studio (CAD / Multiphysics / DOE / Cluster)")
        .open(open)
        .default_width(560.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.tab, WorkbenchTab::CadSketchFeatures, "CAD Sketch & Features");
                ui.selectable_value(&mut state.tab, WorkbenchTab::AssemblySheetMetal, "Assembly & Sheet Metal");
                ui.selectable_value(&mut state.tab, WorkbenchTab::Multiphysics, "Multiphysics");
                ui.selectable_value(&mut state.tab, WorkbenchTab::ParametricOpt, "DOE & NSGA-II");
                ui.selectable_value(&mut state.tab, WorkbenchTab::ClusterMultiGpu, "Cluster / Multi-GPU");
            });
            ui.separator();

            match state.tab {
                WorkbenchTab::CadSketchFeatures => {
                    ui.horizontal(|ui| {
                        ui.label("Leg A:");
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_a).speed(0.1).range(0.1..=50.0));
                        ui.label("Leg B:");
                        ui.add(egui::DragValue::new(&mut state.sketch_leg_b).speed(0.1).range(0.1..=50.0));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pattern count:");
                        ui.add(egui::DragValue::new(&mut state.pattern_count).range(1..=32));
                        ui.label("Pitch (m):");
                        ui.add(egui::DragValue::new(&mut state.pattern_pitch).speed(0.02).range(0.01..=5.0));
                    });
                    if ui.button("Solve Sketch & Evaluate Feature Tree").clicked() {
                        state.run_cad_sketch_and_features();
                    }
                    if !state.cad_report.is_empty() {
                        ui.monospace(&state.cad_report);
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
                    if ui.button("Solve Mates, Sheet Metal & 2D SVG").clicked() {
                        state.run_assembly_and_sheet_metal();
                    }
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
                    if ui.button("Probe Multi-GPU & Partition Slabs").clicked() {
                        state.run_cluster_probe();
                    }
                    if !state.cluster_report.is_empty() {
                        ui.monospace(&state.cluster_report);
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

        st.run_assembly_and_sheet_metal();
        assert!(st.assembly_report.contains("Mates applied="));
        assert!(st.assembly_report.contains("Sheet Metal flat length"));

        st.run_multiphysics();
        assert!(st.multiphysics_report.contains("CHT: T_int="));
        assert!(st.multiphysics_report.contains("Acoustics: FWH OASPL="));
        assert!(st.multiphysics_report.contains("EMAG max_B="));

        st.run_doe_nsga2();
        assert!(st.opt_report.contains("NSGA-II population="));

        st.run_cluster_probe();
        assert!(st.cluster_report.contains("LBM slab decomposition"));
    }
}
