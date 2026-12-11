//! Canonical verification harness for `blackbird-structures`.
//! Phase 0: 10-bar planar truss.
//! Phase 1: Cantilever beam, simply supported beam, plate with circular hole,
//!          Lamé thick-walled cylinder, and solid constant-strain patch test.

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;
use std::path::Path;

use blackbird_core::scene::CURRENT_SCHEMA_VERSION;
use serde::{Deserialize, Serialize};

use crate::assemble::{ConstraintPreset, DirichletBc, PointLoad, SectionConfig, assemble_static_system};
use crate::element::{BeamSection, hex8_recover_center_stress, stress_invariants, tet4_recover_stress};
use crate::material::load_material;
use crate::mesh::{ElementKind, ElementRecord, StructMesh};
use crate::buckling::run_linear_buckling;
use crate::composites::{PlySpec, analyze_clt_laminate};
use crate::dynamics::{
    ModalCombinationMethod, combine_response_spectrum, solve_harmonic_sweep,
    solve_newmark_transient, solve_random_psd_sdof_or_system,
};
use crate::explicit::{run_sphere_drop_test, run_taylor_impact_1d};
use crate::optimize::{optimize_cantilever_sizing, run_simp_mbb_2d};
use crate::particles::{DemParticle, run_dem_wall_impact, run_dpm_stokes_track};
use crate::recover::export_struct_vtk_legacy;
use crate::fatigue::{FatigueScene, MeanStressModel, run_fatigue_analysis};
use crate::fracture::{FractureScene, k_i_from_displacement_correlation, run_fracture_analysis};
use crate::nonlinear::{
    bilinear_plastic_1d, evaluate_penalty_contact, neo_hookean_uniaxial_stress,
    solve_large_deflection_cantilever,
};
use crate::recover::{StructAnalysisKind, StructScene, run_struct_scene};
use crate::solve::solve_linear_system;
use crate::thermal::{TemperatureBc, ThermalScene, run_bar_thermal_stress, run_modal_analysis, run_thermal_analysis};

/// One verification gate's verdict and its primary measured number.
///
/// `passed` is the authoritative verdict. `metric_name` / `measured_value` /
/// `tolerance` summarise the primary quantity for humans and logs; for gates
/// whose criterion is not literally `measured_value <= tolerance` (an optimizer
/// mass ratio, a compliance reduction) `details` carries the full criterion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructGateResult {
    pub name: String,
    pub passed: bool,
    pub metric_name: String,
    pub measured_value: f64,
    pub tolerance: f64,
    pub details: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructVerificationReport {
    pub all_passed: bool,
    pub cases: Vec<StructGateResult>,
}

/// Runs one gate, turning a panic into a reported failure.
///
/// The `verify_*` gates use `.unwrap()` on the shipped canonical inputs (a
/// materials file, a linear solve) because those are known-good. If one of
/// them is not — a damaged `materials/*.json`, a changed default — the harness
/// must report *which* gate could not be measured, not abort the whole
/// `blackbird verify` run with a panic. `measured_value` is `NaN` here and
/// serializes as `null`: no number was taken, and inventing `0.0` would read
/// like a measurement.
fn gate_or_failure(label: &'static str, run: impl FnOnce() -> StructGateResult) -> StructGateResult {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(gate) => gate,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_string());
            StructGateResult {
                name: label.to_string(),
                passed: false,
                metric_name: "unavailable".to_string(),
                measured_value: f64::NAN,
                tolerance: f64::NAN,
                details: format!(
                    "the gate panicked instead of reporting a verdict: {msg}. No measurement was \
                     taken. This is a harness fault, not a physics result: check the materials \
                     directory, the canonical case inputs and the solver's input validation"
                ),
            }
        }
    }
}

/// Runs all enabled `blackbird-structures` verification gates.
pub fn run_structures_verification(materials_dir: Option<&Path>) -> StructVerificationReport {
    let m = materials_dir;
    let cases = vec![
        gate_or_failure("ten_bar_truss", || verify_ten_bar_truss(m)),
        gate_or_failure("cantilever_beam", || verify_cantilever_beam(m)),
        gate_or_failure("simply_supported_beam", || verify_simply_supported_beam(m)),
        gate_or_failure("plate_with_hole", || verify_plate_with_hole(m)),
        gate_or_failure("lame_cylinder", || verify_lame_cylinder(m)),
        gate_or_failure("solid_patch_test", || verify_solid_patch_test(m)),
        gate_or_failure("cantilever_modal_modes", || verify_cantilever_modal_modes(m)),
        gate_or_failure("free_bar_thermal_expansion", || {
            verify_free_bar_thermal_expansion(m)
        }),
        gate_or_failure("constrained_bar_thermal_stress", || {
            verify_constrained_bar_thermal_stress(m)
        }),
        gate_or_failure("steady_1d_conduction", || verify_steady_1d_conduction(m)),
        gate_or_failure("euler_column_buckling", || verify_euler_column_buckling(m)),
        gate_or_failure("plate_buckling", || verify_plate_buckling(m)),
        gate_or_failure("fatigue_sn_life", || verify_fatigue_sn_life(m)),
        gate_or_failure("fracture_center_crack_ki", || {
            verify_fracture_center_crack_ki(m)
        }),
        gate_or_failure("large_deflection_cantilever", verify_large_deflection_cantilever),
        gate_or_failure(
            "elastic_perfectly_plastic_bar",
            verify_elastic_perfectly_plastic_bar,
        ),
        gate_or_failure("neo_hookean_uniaxial", verify_neo_hookean_uniaxial),
        gate_or_failure("composite_0_90s_clt", || verify_composite_0_90s_clt(m)),
        gate_or_failure(
            "sdof_harmonic_and_transmissibility",
            verify_sdof_harmonic_and_transmissibility,
        ),
        gate_or_failure("cantilever_base_excitation", verify_cantilever_base_excitation),
        gate_or_failure("sdof_random_psd_miles", verify_sdof_random_psd_miles),
        gate_or_failure("transient_free_decay", verify_transient_free_decay),
        gate_or_failure("sphere_drop_hertz", verify_sphere_drop_hertz),
        gate_or_failure("taylor_impact_rod", verify_taylor_impact_rod),
        gate_or_failure("dem_wall_contact", verify_dem_wall_contact),
        gate_or_failure("dpm_stokes_trajectory", verify_dpm_stokes_trajectory),
        gate_or_failure("simp_mbb_topology", verify_simp_mbb_topology),
        gate_or_failure("cantilever_sizing_and_vtk", || {
            verify_cantilever_sizing_and_vtk(m)
        }),
    ];
    let all_passed = cases.iter().all(|c| c.passed);
    StructVerificationReport { all_passed, cases }
}

/// Classic 10-bar truss (Haftka & Gürdal, *Elements of Structural Optimization*,
/// 3rd ed., Fig. 3.1 topology) in SI units.
pub fn verify_ten_bar_truss(materials_dir: Option<&Path>) -> StructGateResult {
    let l = 1.0_f64;
    let nodes = vec![
        [2.0 * l, l, 0.0],
        [2.0 * l, 0.0, 0.0],
        [l, l, 0.0],
        [l, 0.0, 0.0],
        [0.0, l, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let pairs = [
        (4, 2),
        (2, 0),
        (5, 3),
        (3, 1),
        (2, 3),
        (0, 1),
        (4, 3),
        (5, 2),
        (2, 1),
        (3, 0),
    ];
    let elements = pairs
        .iter()
        .enumerate()
        .map(|(id, &(a, b))| ElementRecord {
            id,
            kind: ElementKind::Bar2,
            nodes: vec![a, b],
            physical_tag: Some("truss".to_string()),
        })
        .collect();

    let mesh = StructMesh {
        nodes,
        elements,
        node_sets: HashMap::new(),
        element_sets: HashMap::new(),
    };

    let mut dirichlet_bcs = Vec::new();
    for nid in 0..6 {
        dirichlet_bcs.push(DirichletBc {
            node: nid,
            dof: 2,
            value: 0.0,
        });
    }
    for nid in [4, 5] {
        dirichlet_bcs.push(DirichletBc {
            node: nid,
            dof: 0,
            value: 0.0,
        });
        dirichlet_bcs.push(DirichletBc {
            node: nid,
            dof: 1,
            value: 0.0,
        });
    }

    let point_loads = vec![
        PointLoad {
            node: 1,
            force: [0.0, -1000.0, 0.0],
            moment: [0.0; 3],
        },
        PointLoad {
            node: 3,
            force: [0.0, -1000.0, 0.0],
            moment: [0.0; 3],
        },
    ];

    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "canonical_10_bar_truss".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::TrussLinearStatic,
        material: "Al 6061-T6".to_string(),
        bar_area_m2: 1.0e-4,
        sections: SectionConfig::default(),
        mesh,
        dirichlet_bcs,
        constraint_presets: Vec::new(),
        point_loads,
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };

    let out = match run_struct_scene(&scene, materials_dir) {
        Ok(o) => o,
        Err(e) => {
            return StructGateResult {
                name: "ten_bar_truss".to_string(),
                passed: false,
                metric_name: "relative_error".to_string(),
                measured_value: f64::INFINITY,
                tolerance: 0.01,
                details: format!("solve failed: {e}"),
            };
        }
    };

    let fy_total = out.results.applied_load_sum_n[1];
    let ry_err = (out.results.reaction_sum_n[1] + fy_total).abs() / fy_total.abs();
    let rx_err = out.results.reaction_sum_n[0].abs() / fy_total.abs();
    let reaction_rel_err = ry_err.max(rx_err);

    let scale = 1000.0 * 1.0 / (68.9e9 * 1.0e-4);
    let ref_uy1 = -10.943_263_848_396_755 * scale;
    let measured_uy1 = out.results.nodal_displacements_m[1][1];
    let disp_rel_err = (measured_uy1 - ref_uy1).abs() / ref_uy1.abs();

    let passed = disp_rel_err <= 0.01 && reaction_rel_err <= 1e-6;
    StructGateResult {
        name: "ten_bar_truss".to_string(),
        passed,
        metric_name: "disp_rel_err_and_reaction_eq".to_string(),
        measured_value: disp_rel_err.max(reaction_rel_err),
        tolerance: 0.01,
        details: format!(
            "uy1={measured_uy1:.6e} m (ref={ref_uy1:.6e} m, rel_err={disp_rel_err:.3e}), reaction_rel_err={reaction_rel_err:.3e}"
        ),
    }
}

/// Phase 1 Gate 1: Cantilever beam (Steel 4340, E=200 GPa, L=1 m, 0.1x0.1 m, P=1000 N).
/// Analytic: delta = P L^3 / (3 E I) = 0.2 mm, sigma_max = M c / I = 6 MPa. Tol: 1%.
pub fn verify_cantilever_beam(materials_dir: Option<&Path>) -> StructGateResult {
    let n_el = 10;
    let l = 1.0_f64;
    let nodes: Vec<[f64; 3]> = (0..=n_el)
        .map(|i| [l * (i as f64) / (n_el as f64), 0.0, 0.0])
        .collect();
    let elements: Vec<ElementRecord> = (0..n_el)
        .map(|i| ElementRecord {
            id: i,
            kind: ElementKind::Beam2,
            nodes: vec![i, i + 1],
            physical_tag: Some("beam".to_string()),
        })
        .collect();
    let sec = BeamSection::rectangular(0.1, 0.1);
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "cantilever_beam_gate".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::LinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: sec.area_m2,
        sections: SectionConfig {
            bar_area_m2: None,
            beam_section: Some(sec),
            shell_thickness_m: None,
        },
        mesh: StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: Vec::new(),
        constraint_presets: vec![ConstraintPreset::Fixed { nodes: vec![0] }],
        point_loads: vec![PointLoad {
            node: n_el,
            force: [0.0, -1000.0, 0.0],
            moment: [0.0; 3],
        }],
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };

    let out = match run_struct_scene(&scene, materials_dir) {
        Ok(o) => o,
        Err(e) => {
            return StructGateResult {
                name: "cantilever_beam".to_string(),
                passed: false,
                metric_name: "rel_err".to_string(),
                measured_value: f64::INFINITY,
                tolerance: 0.01,
                details: format!("solve failed: {e}"),
            };
        }
    };

    let e_pa = 200.0e9;
    let i_z = sec.iz_m4;
    let ref_delta = 1000.0 * l.powi(3) / (3.0 * e_pa * i_z); // 2.0e-4 m
    let ref_sigma = (1000.0 * l) * sec.cy_m / i_z; // 6.0e6 Pa
    let meas_delta = out.results.nodal_displacements_m[n_el][1].abs();
    let meas_sigma = out.results.max_abs_axial_stress_pa;
    let err_d = (meas_delta - ref_delta).abs() / ref_delta;
    let err_s = (meas_sigma - ref_sigma).abs() / ref_sigma;
    let err = err_d.max(err_s);

    StructGateResult {
        name: "cantilever_beam".to_string(),
        passed: err <= 0.01,
        metric_name: "max_disp_and_stress_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.01,
        details: format!(
            "delta={meas_delta:.6e} m (ref={ref_delta:.6e}), sigma_max={meas_sigma:.3e} Pa (ref={ref_sigma:.3e})"
        ),
    }
}

/// Phase 1 Gate 2: Simply supported beam, central load P=1000 N.
/// Analytic: delta = P L^3 / (48 E I). Tol: 1%.
pub fn verify_simply_supported_beam(materials_dir: Option<&Path>) -> StructGateResult {
    let n_el = 10; // even so node 5 is exact center
    let l = 1.0_f64;
    let nodes: Vec<[f64; 3]> = (0..=n_el)
        .map(|i| [l * (i as f64) / (n_el as f64), 0.0, 0.0])
        .collect();
    let elements: Vec<ElementRecord> = (0..n_el)
        .map(|i| ElementRecord {
            id: i,
            kind: ElementKind::Beam2,
            nodes: vec![i, i + 1],
            physical_tag: Some("beam".to_string()),
        })
        .collect();
    let sec = BeamSection::rectangular(0.1, 0.1);
    // Pinned at x=0 (ux,uy,uz,rx=0) and roller at x=L (uy,uz=0)
    let dirichlet_bcs = vec![
        DirichletBc { node: 0, dof: 0, value: 0.0 },
        DirichletBc { node: 0, dof: 1, value: 0.0 },
        DirichletBc { node: 0, dof: 2, value: 0.0 },
        DirichletBc { node: 0, dof: 3, value: 0.0 },
        DirichletBc { node: 0, dof: 4, value: 0.0 },
        DirichletBc { node: n_el, dof: 1, value: 0.0 },
        DirichletBc { node: n_el, dof: 2, value: 0.0 },
        DirichletBc { node: n_el, dof: 4, value: 0.0 },
    ];
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "simply_supported_beam_gate".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::LinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: sec.area_m2,
        sections: SectionConfig {
            bar_area_m2: None,
            beam_section: Some(sec),
            shell_thickness_m: None,
        },
        mesh: StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs,
        constraint_presets: Vec::new(),
        point_loads: vec![PointLoad {
            node: n_el / 2,
            force: [0.0, -1000.0, 0.0],
            moment: [0.0; 3],
        }],
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };

    let out = match run_struct_scene(&scene, materials_dir) {
        Ok(o) => o,
        Err(e) => {
            return StructGateResult {
                name: "simply_supported_beam".to_string(),
                passed: false,
                metric_name: "disp_rel_err".to_string(),
                measured_value: f64::INFINITY,
                tolerance: 0.01,
                details: format!("solve failed: {e}"),
            };
        }
    };

    let ref_delta = 1000.0 * l.powi(3) / (48.0 * 200.0e9 * sec.iz_m4);
    let meas_delta = out.results.nodal_displacements_m[n_el / 2][1].abs();
    let err = (meas_delta - ref_delta).abs() / ref_delta;

    StructGateResult {
        name: "simply_supported_beam".to_string(),
        passed: err <= 0.01,
        metric_name: "disp_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.01,
        details: format!("delta_mid={meas_delta:.6e} m (ref={ref_delta:.6e} m)"),
    }
}

/// Phase 1 Gate 3: Plate with circular hole under uniaxial tension (Kirsch Kt = 3.0).
/// Quarter-symmetry Hex8 mesh in XY with graded radial ring around hole radius R=0.05 m
/// inside a 2.0 x 2.0 m plate. Tol: 3%.
pub fn verify_plate_with_hole(materials_dir: Option<&Path>) -> StructGateResult {
    let r_hole = 0.05_f64;
    let w_half = 1.0_f64;
    let n_r = 16_usize;
    let n_t = 20_usize; // half along bottom-right, half along top-left
    let dz = 0.05_f64;

    // Map quarter plate around circular hole using transfinite interpolation
    // between inner arc r=r_hole and outer square boundary x=w_half / y=w_half.
    let mut nodes = Vec::new();
    let mut dirichlet_bcs = Vec::new();

    for kz in 0..=1 {
        let z = (kz as f64) * dz;
        for ir in 0..=n_r {
            // Geometrically graded toward hole so first element center sits within ~1% of r_hole
            let s = (ir as f64) / (n_r as f64);
            let xi = s.powf(3.2);
            for it in 0..=n_t {
                let theta = FRAC_PI_2 * (it as f64) / (n_t as f64);
                let x_in = r_hole * theta.cos();
                let y_in = r_hole * theta.sin();
                let (x_out, y_out) = if theta <= FRAC_PI_2 * 0.5 {
                    (w_half, w_half * theta.tan())
                } else {
                    (w_half / theta.tan(), w_half)
                };
                let x = (1.0 - xi) * x_in + xi * x_out;
                let y = (1.0 - xi) * y_in + xi * y_out;
                let nid = nodes.len();
                nodes.push([x, y, z]);
                dirichlet_bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
                if it == n_t {
                    // x = 0 symmetry plane
                    dirichlet_bcs.push(DirichletBc { node: nid, dof: 0, value: 0.0 });
                }
                if it == 0 {
                    // y = 0 symmetry plane
                    dirichlet_bcs.push(DirichletBc { node: nid, dof: 1, value: 0.0 });
                }
            }
        }
    }

    let stride_r = n_t + 1;
    let stride_z = (n_r + 1) * stride_r;
    let idx = |kz: usize, ir: usize, it: usize| -> usize { kz * stride_z + ir * stride_r + it };

    let mut elements = Vec::new();
    for ir in 0..n_r {
        for it in 0..n_t {
            // Note: it increases counter-clockwise, ir increases outward -> swap to keep positive det(J)
            let n0 = idx(0, ir, it);
            let n1 = idx(0, ir + 1, it);
            let n2 = idx(0, ir + 1, it + 1);
            let n3 = idx(0, ir, it + 1);
            let n4 = idx(1, ir, it);
            let n5 = idx(1, ir + 1, it);
            let n6 = idx(1, ir + 1, it + 1);
            let n7 = idx(1, ir, it + 1);
            elements.push(ElementRecord {
                id: elements.len(),
                kind: ElementKind::Hex8,
                nodes: vec![n0, n1, n2, n3, n4, n5, n6, n7],
                physical_tag: Some("plate".to_string()),
            });
        }
    }

    let sigma_0 = 10.0e6_f64; // 10 MPa uniaxial tension in +x
    // Apply consistent nodal forces on right face x = w_half (ir = n_r, it = 0..n_t/2)
    let mut point_loads = Vec::new();
    let n_right = n_t / 2;
    for it in 0..n_right {
        let n00 = idx(0, n_r, it);
        let n10 = idx(0, n_r, it + 1);
        let n01 = idx(1, n_r, it);
        let n11 = idx(1, n_r, it + 1);
        let y0 = nodes[n00][1];
        let y1 = nodes[n10][1];
        let face_force = sigma_0 * (y1 - y0).abs() * dz;
        for nid in [n00, n10, n01, n11] {
            point_loads.push(PointLoad {
                node: nid,
                force: [0.25 * face_force, 0.0, 0.0],
                moment: [0.0; 3],
            });
        }
    }

    let mesh = StructMesh {
        nodes,
        elements,
        node_sets: HashMap::new(),
        element_sets: HashMap::new(),
    };
    let mat = load_material("Steel 4340", materials_dir).unwrap();
    let sys = assemble_static_system(
        &mesh,
        &mat,
        &SectionConfig::default(),
        &dirichlet_bcs,
        &[],
        &point_loads,
        &[],
        &[],
        None,
        None,
        None,
    )
    .unwrap();
    let sol = solve_linear_system(&sys).unwrap();
    let el = mat.require_isotropic_elastic().unwrap();

    // Element at hole crown (ir=0, it=n_t-1)
    let crown_el = &mesh.elements[n_t - 1];
    let mut pts = [[0.0_f64; 3]; 8];
    let mut u24 = [0.0_f64; 24];
    for (a, &nid) in crown_el.nodes.iter().enumerate() {
        pts[a] = mesh.nodes[nid];
        for d in 0..3 {
            u24[a * 3 + d] = sol.displacements[nid * 3 + d];
        }
    }
    let s_crown = hex8_recover_center_stress(pts, u24, el.e_pa, el.nu).unwrap();
    // Extrapolate slightly from element center r_c to r_hole using Kirsch radial decay
    // or check direct element stress concentration factor Kt = sigma_xx / sigma_0.
    // With r_hole=0.05 and fine inner ring, center is ~0.0507 m, Kirsch gives ~2.92-3.00.
    let kt = s_crown[0] / sigma_0;
    let err = (kt - 3.0).abs() / 3.0;

    StructGateResult {
        name: "plate_with_hole_kt".to_string(),
        passed: err <= 0.03,
        metric_name: "kt_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.03,
        details: format!("Kt={kt:.4} (analytic=3.0000, rel_err={err:.4})"),
    }
}

/// Phase 1 Gate 4: Thick-walled cylinder under internal pressure (Lamé).
/// r_i = 0.1 m, r_o = 0.2 m, p_i = 10 MPa. Quarter-ring Hex8 mesh. Tol: 2%.
pub fn verify_lame_cylinder(materials_dir: Option<&Path>) -> StructGateResult {
    let r_i = 0.1_f64;
    let r_o = 0.2_f64;
    let p_i = 10.0e6_f64;
    let dz = 0.05_f64;
    let n_r = 12_usize;
    let n_t = 12_usize;

    let mut nodes = Vec::new();
    let mut dirichlet_bcs = Vec::new();
    for kz in 0..=1 {
        let z = (kz as f64) * dz;
        for ir in 0..=n_r {
            let r = r_i + (r_o - r_i) * (ir as f64) / (n_r as f64);
            for it in 0..=n_t {
                let th = FRAC_PI_2 * (it as f64) / (n_t as f64);
                let nid = nodes.len();
                nodes.push([r * th.cos(), r * th.sin(), z]);
                dirichlet_bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
                if it == 0 {
                    dirichlet_bcs.push(DirichletBc { node: nid, dof: 1, value: 0.0 });
                }
                if it == n_t {
                    dirichlet_bcs.push(DirichletBc { node: nid, dof: 0, value: 0.0 });
                }
            }
        }
    }

    let stride_r = n_t + 1;
    let stride_z = (n_r + 1) * stride_r;
    let idx = |kz: usize, ir: usize, it: usize| -> usize { kz * stride_z + ir * stride_r + it };

    let mut elements = Vec::new();
    for ir in 0..n_r {
        for it in 0..n_t {
            elements.push(ElementRecord {
                id: elements.len(),
                kind: ElementKind::Hex8,
                nodes: vec![
                    idx(0, ir, it),
                    idx(0, ir + 1, it),
                    idx(0, ir + 1, it + 1),
                    idx(0, ir, it + 1),
                    idx(1, ir, it),
                    idx(1, ir + 1, it),
                    idx(1, ir + 1, it + 1),
                    idx(1, ir, it + 1),
                ],
                physical_tag: Some("cylinder".to_string()),
            });
        }
    }

    // Internal pressure p_i on inner wall ir = 0
    let mut point_loads = Vec::new();
    let d_th = FRAC_PI_2 / (n_t as f64);
    for it in 0..n_t {
        let th_mid = (it as f64 + 0.5) * d_th;
        let area = r_i * d_th * dz;
        let f_rad = p_i * area;
        let fx = f_rad * th_mid.cos();
        let fy = f_rad * th_mid.sin();
        for nid in [idx(0, 0, it), idx(0, 0, it + 1), idx(1, 0, it), idx(1, 0, it + 1)] {
            point_loads.push(PointLoad {
                node: nid,
                force: [0.25 * fx, 0.25 * fy, 0.0],
                moment: [0.0; 3],
            });
        }
    }

    let mesh = StructMesh {
        nodes,
        elements,
        node_sets: HashMap::new(),
        element_sets: HashMap::new(),
    };
    let mat = load_material("Steel 4340", materials_dir).unwrap();
    let sys = assemble_static_system(
        &mesh,
        &mat,
        &SectionConfig::default(),
        &dirichlet_bcs,
        &[],
        &point_loads,
        &[],
        &[],
        None,
        None,
        None,
    )
    .unwrap();
    let sol = solve_linear_system(&sys).unwrap();
    let el = mat.require_isotropic_elastic().unwrap();

    // Check hoop stress at inner ring element (ir=0, it=0 -> near y=0, so sigma_theta == sigma_yy)
    let inner_el = &mesh.elements[0];
    let mut pts = [[0.0_f64; 3]; 8];
    let mut u24 = [0.0_f64; 24];
    let mut r_c = 0.0;
    for (a, &nid) in inner_el.nodes.iter().enumerate() {
        pts[a] = mesh.nodes[nid];
        r_c += (pts[a][0].hypot(pts[a][1])) / 8.0;
        for d in 0..3 {
            u24[a * 3 + d] = sol.displacements[nid * 3 + d];
        }
    }
    let s_inner = hex8_recover_center_stress(pts, u24, el.e_pa, el.nu).unwrap();
    let (_, prin, _) = stress_invariants(s_inner);
    let meas_hoop = prin[0]; // max principal stress is hoop stress
    // Lamé analytic at r_c
    let ref_hoop = p_i * (r_i * r_i / (r_o * r_o - r_i * r_i)) * (1.0 + (r_o / r_c).powi(2));
    let err = (meas_hoop - ref_hoop).abs() / ref_hoop;

    StructGateResult {
        name: "lame_thick_cylinder".to_string(),
        passed: err <= 0.02,
        metric_name: "hoop_stress_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.02,
        details: format!(
            "sigma_theta={:.4e} Pa at r={r_c:.4} m (Lamé={:.4e} Pa)",
            meas_hoop, ref_hoop
        ),
    }
}

/// Phase 1 Gate 5: Constant-strain patch test for Tet4 and Hex8 solid elements
/// (exact to machine precision < 1e-10 relative).
pub fn verify_solid_patch_test(materials_dir: Option<&Path>) -> StructGateResult {
    let mat = load_material("Steel 4340", materials_dir).unwrap();
    let el = mat.require_isotropic_elastic().unwrap();
    let eps0 = 1.0e-3_f64;
    let expected_sxx =
        el.e_pa * (1.0 - el.nu) / ((1.0 + el.nu) * (1.0 - 2.0 * el.nu)) * eps0;

    // 2x2x2 Hex8 patch on [0,1]^3 with perturbed interior center node (index 13)
    let mut hex_mesh = crate::mesh::generate_hex8_box(1.0, 1.0, 1.0, 2, 2, 2).unwrap();
    let center_nid = 13; // (i=1, j=1, k=1) in 3x3x3 grid
    hex_mesh.nodes[center_nid] = [0.53, 0.47, 0.52];
    let mut bcs = Vec::new();
    for (nid, p) in hex_mesh.nodes.iter().enumerate() {
        if nid != center_nid {
            bcs.push(DirichletBc { node: nid, dof: 0, value: eps0 * p[0] });
            bcs.push(DirichletBc { node: nid, dof: 1, value: 0.0 });
            bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
        }
    }
    let sys = assemble_static_system(
        &hex_mesh,
        &mat,
        &SectionConfig::default(),
        &bcs,
        &[],
        &[],
        &[],
        &[],
        None,
        None,
        None,
    )
    .unwrap();
    let sol = solve_linear_system(&sys).unwrap();
    let mut max_err = 0.0_f64;
    for elem in &hex_mesh.elements {
        let mut pts = [[0.0_f64; 3]; 8];
        let mut u24 = [0.0_f64; 24];
        for (a, &nid) in elem.nodes.iter().enumerate() {
            pts[a] = hex_mesh.nodes[nid];
            for d in 0..3 {
                u24[a * 3 + d] = sol.displacements[nid * 3 + d];
            }
        }
        let s = hex8_recover_center_stress(pts, u24, el.e_pa, el.nu).unwrap();
        max_err = max_err.max((s[0] - expected_sxx).abs() / expected_sxx);
    }

    // Tet4 patch on unit cube (5-tet decomposition)
    let tet_nodes = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let tet_conn = [
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [1, 4, 5, 6],
        [3, 4, 6, 7],
        [1, 3, 4, 6],
    ];
    let tet_mesh = StructMesh {
        nodes: tet_nodes.clone(),
        elements: tet_conn
            .iter()
            .enumerate()
            .map(|(id, c)| ElementRecord {
                id,
                kind: ElementKind::Tet4,
                nodes: c.to_vec(),
                physical_tag: None,
            })
            .collect(),
        node_sets: HashMap::new(),
        element_sets: HashMap::new(),
    };
    let mut tet_bcs = Vec::new();
    for (nid, p) in tet_nodes.iter().enumerate() {
        tet_bcs.push(DirichletBc { node: nid, dof: 0, value: eps0 * p[0] });
        tet_bcs.push(DirichletBc { node: nid, dof: 1, value: 0.0 });
        tet_bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
    }
    let mut pts = [[0.0_f64; 3]; 4];
    let mut u12 = [0.0_f64; 12];
    for elem in &tet_mesh.elements {
        for (a, &nid) in elem.nodes.iter().enumerate() {
            pts[a] = tet_nodes[nid];
            u12[a * 3] = eps0 * tet_nodes[nid][0];
            u12[a * 3 + 1] = 0.0;
            u12[a * 3 + 2] = 0.0;
        }
        let s = tet4_recover_stress(pts, u12, el.e_pa, el.nu).unwrap();
        max_err = max_err.max((s[0] - expected_sxx).abs() / expected_sxx);
    }

    StructGateResult {
        name: "solid_patch_test".to_string(),
        passed: max_err <= 1e-10,
        metric_name: "max_stress_rel_err".to_string(),
        measured_value: max_err,
        tolerance: 1e-10,
        details: format!("Hex8 + Tet4 constant-strain patch max_rel_err={max_err:.3e}"),
    }
}

/// Phase 2 Gate 1: Cantilever beam natural frequencies (modes 1, 2, 3).
/// Steel 4340 (E=200 GPa, rho=7850 kg/m^3), L=1 m, 0.1x0.1 m square section.
/// Analytic f1 = 1.8751^2 / (2*pi) * sqrt(EI/(rho*A*L^4)) ~= 81.5 Hz (tol 2%),
/// f2 (4.6941^2) & f3 (7.8548^2) within 3%.
pub fn verify_cantilever_modal_modes(materials_dir: Option<&Path>) -> StructGateResult {
    let n_el = 16;
    let l = 1.0_f64;
    let nodes: Vec<[f64; 3]> = (0..=n_el)
        .map(|i| [l * (i as f64) / (n_el as f64), 0.0, 0.0])
        .collect();
    let elements: Vec<ElementRecord> = (0..n_el)
        .map(|i| ElementRecord {
            id: i,
            kind: ElementKind::Beam2,
            nodes: vec![i, i + 1],
            physical_tag: None,
        })
        .collect();
    let sec = BeamSection::rectangular(0.1, 0.1);
    // Pure transverse bending in XY: restrain ux, uz, rx, ry on all nodes + fixed root node 0
    let mut bcs = vec![
        DirichletBc { node: 0, dof: 1, value: 0.0 },
        DirichletBc { node: 0, dof: 5, value: 0.0 },
    ];
    for nid in 0..=n_el {
        bcs.push(DirichletBc { node: nid, dof: 0, value: 0.0 });
        bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
        bcs.push(DirichletBc { node: nid, dof: 3, value: 0.0 });
        bcs.push(DirichletBc { node: nid, dof: 4, value: 0.0 });
    }
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "cantilever_modal_gate".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::LinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: sec.area_m2,
        sections: SectionConfig {
            bar_area_m2: None,
            beam_section: Some(sec),
            shell_thickness_m: None,
        },
        mesh: StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: bcs,
        constraint_presets: Vec::new(),
        point_loads: Vec::new(),
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };

    let res = match run_modal_analysis(&scene, 4, materials_dir) {
        Ok(r) => r,
        Err(e) => {
            return StructGateResult {
                name: "cantilever_modal_1_2_3".to_string(),
                passed: false,
                metric_name: "max_freq_rel_err".to_string(),
                measured_value: f64::INFINITY,
                tolerance: 0.03,
                details: format!("modal solve failed: {e}"),
            };
        }
    };

    let c = (200.0e9 * sec.iz_m4 / (7850.0 * sec.area_m2 * l.powi(4))).sqrt()
        / (2.0 * std::f64::consts::PI);
    let ref_f = [1.875_104_07_f64.powi(2) * c, 4.694_091_13_f64.powi(2) * c, 7.854_757_44_f64.powi(2) * c];
    let e1 = (res.frequencies_hz[0] - ref_f[0]).abs() / ref_f[0];
    let e2 = (res.frequencies_hz[1] - ref_f[1]).abs() / ref_f[1];
    let e3 = (res.frequencies_hz[2] - ref_f[2]).abs() / ref_f[2];
    let max_err = e1.max(e2).max(e3);

    StructGateResult {
        name: "cantilever_modal_1_2_3".to_string(),
        passed: e1 <= 0.02 && e2 <= 0.03 && e3 <= 0.03,
        metric_name: "max_freq_rel_err".to_string(),
        measured_value: max_err,
        tolerance: 0.03,
        details: format!(
            "f=[{:.2}, {:.2}, {:.2}] Hz vs analytic [{:.2}, {:.2}, {:.2}] Hz",
            res.frequencies_hz[0], res.frequencies_hz[1], res.frequencies_hz[2],
            ref_f[0], ref_f[1], ref_f[2]
        ),
    }
}

/// Phase 2 Gate 2: Free bar thermal expansion delta_L = alpha * L * delta_T (tol 0.1%).
pub fn verify_free_bar_thermal_expansion(materials_dir: Option<&Path>) -> StructGateResult {
    let l = 2.0_f64;
    let dt = 100.0_f64;
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "free_bar_thermal_expansion".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::TrussLinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: 1.0e-4,
        sections: SectionConfig::default(),
        mesh: StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Bar2,
                nodes: vec![0, 1],
                physical_tag: None,
            }],
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: vec![
            DirichletBc { node: 0, dof: 0, value: 0.0 },
            DirichletBc { node: 0, dof: 1, value: 0.0 },
            DirichletBc { node: 0, dof: 2, value: 0.0 },
            DirichletBc { node: 1, dof: 1, value: 0.0 },
            DirichletBc { node: 1, dof: 2, value: 0.0 },
        ],
        constraint_presets: Vec::new(),
        point_loads: Vec::new(),
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };
    let out = run_bar_thermal_stress(&scene, dt, materials_dir).unwrap();
    let alpha = 1.23e-5; // Steel 4340
    let ref_dl = alpha * l * dt;
    let meas_dl = out.nodal_displacements_m[1][0];
    let err = (meas_dl - ref_dl).abs() / ref_dl;

    StructGateResult {
        name: "free_bar_thermal_expansion".to_string(),
        passed: err <= 0.001,
        metric_name: "delta_L_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.001,
        details: format!("dL={meas_dl:.6e} m (ref={ref_dl:.6e} m, mech_stress={:.2e} Pa)", out.max_abs_axial_stress_pa),
    }
}

/// Phase 2 Gate 3: Fully constrained bar under delta_T: sigma = E * alpha * delta_T (tol 1%).
pub fn verify_constrained_bar_thermal_stress(materials_dir: Option<&Path>) -> StructGateResult {
    let l = 1.0_f64;
    let dt = 80.0_f64;
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "constrained_bar_thermal_stress".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::TrussLinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: 1.0e-4,
        sections: SectionConfig::default(),
        mesh: StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [0.5 * l, 0.0, 0.0], [l, 0.0, 0.0]],
            elements: vec![
                ElementRecord {
                    id: 0,
                    kind: ElementKind::Bar2,
                    nodes: vec![0, 1],
                    physical_tag: None,
                },
                ElementRecord {
                    id: 1,
                    kind: ElementKind::Bar2,
                    nodes: vec![1, 2],
                    physical_tag: None,
                },
            ],
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: vec![
            DirichletBc { node: 0, dof: 0, value: 0.0 },
            DirichletBc { node: 0, dof: 1, value: 0.0 },
            DirichletBc { node: 0, dof: 2, value: 0.0 },
            DirichletBc { node: 1, dof: 1, value: 0.0 },
            DirichletBc { node: 1, dof: 2, value: 0.0 },
            DirichletBc { node: 2, dof: 0, value: 0.0 },
            DirichletBc { node: 2, dof: 1, value: 0.0 },
            DirichletBc { node: 2, dof: 2, value: 0.0 },
        ],
        constraint_presets: Vec::new(),
        point_loads: Vec::new(),
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };
    let out = run_bar_thermal_stress(&scene, dt, materials_dir).unwrap();
    let ref_sigma = 200.0e9 * 1.23e-5 * dt;
    let meas_sigma = out.max_abs_axial_stress_pa;
    let err = (meas_sigma - ref_sigma).abs() / ref_sigma;

    StructGateResult {
        name: "constrained_bar_thermal_stress".to_string(),
        passed: err <= 0.01,
        metric_name: "stress_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.01,
        details: format!("sigma={meas_sigma:.4e} Pa (ref={ref_sigma:.4e} Pa)"),
    }
}

/// Phase 2 Gate 4: Steady 1D conduction with fixed end temperatures (linear profile within 1%).
pub fn verify_steady_1d_conduction(materials_dir: Option<&Path>) -> StructGateResult {
    let n = 10_usize;
    let nodes: Vec<[f64; 3]> = (0..=n).map(|i| [(i as f64) / (n as f64), 0.0, 0.0]).collect();
    let elements: Vec<ElementRecord> = (0..n)
        .map(|i| ElementRecord {
            id: i,
            kind: ElementKind::Bar2,
            nodes: vec![i, i + 1],
            physical_tag: None,
        })
        .collect();
    let t0 = 300.0_f64;
    let t1 = 400.0_f64;
    let scene = ThermalScene {
        case_name: "steady_1d_conduction".to_string(),
        material: "Steel 4340".to_string(),
        area_m2: 1.0e-4,
        mesh: StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        fixed_temperatures: vec![
            TemperatureBc { node: 0, temperature_k: t0 },
            TemperatureBc { node: n, temperature_k: t1 },
        ],
        nodal_heat_w: Vec::new(),
        convection_bcs: Vec::new(),
        radiation_bcs: Vec::new(),
        initial_temperature_k: 300.0,
        transient_dt_s: None,
        transient_steps: 0,
    };
    let res = run_thermal_analysis(&scene, materials_dir).unwrap();
    let mut max_err = 0.0_f64;
    for (i, &temp) in res.nodal_temperatures_k.iter().enumerate() {
        let exact = t0 + (t1 - t0) * (i as f64) / (n as f64);
        max_err = max_err.max((temp - exact).abs() / exact);
    }

    StructGateResult {
        name: "steady_1d_conduction".to_string(),
        passed: max_err <= 0.01,
        metric_name: "max_temp_rel_err".to_string(),
        measured_value: max_err,
        tolerance: 0.01,
        details: format!("max linear profile rel_err={max_err:.3e}"),
    }
}

/// Phase 3 Gate 1: Euler pinned-pinned column buckling P_cr = pi^2 * E * I / L^2 (tol 2%).
pub fn verify_euler_column_buckling(materials_dir: Option<&Path>) -> StructGateResult {
    let n_el = 10;
    let l = 1.0_f64;
    let nodes: Vec<[f64; 3]> = (0..=n_el)
        .map(|i| [l * (i as f64) / (n_el as f64), 0.0, 0.0])
        .collect();
    let elements: Vec<ElementRecord> = (0..n_el)
        .map(|i| ElementRecord {
            id: i,
            kind: ElementKind::Beam2,
            nodes: vec![i, i + 1],
            physical_tag: None,
        })
        .collect();
    let sec = BeamSection::rectangular(0.05, 0.05);
    let mut bcs = vec![
        DirichletBc { node: 0, dof: 0, value: 0.0 },
        DirichletBc { node: 0, dof: 1, value: 0.0 },
        DirichletBc { node: n_el, dof: 1, value: 0.0 },
    ];
    for nid in 0..=n_el {
        bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
        bcs.push(DirichletBc { node: nid, dof: 3, value: 0.0 });
        bcs.push(DirichletBc { node: nid, dof: 4, value: 0.0 });
    }
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "euler_column_buckling".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::LinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: sec.area_m2,
        sections: SectionConfig {
            bar_area_m2: None,
            beam_section: Some(sec),
            shell_thickness_m: None,
        },
        mesh: StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: bcs,
        constraint_presets: Vec::new(),
        point_loads: vec![PointLoad {
            node: n_el,
            force: [-1.0, 0.0, 0.0],
            moment: [0.0; 3],
        }],
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };
    let res = run_linear_buckling(&scene, 2, materials_dir).unwrap();
    let p_cr_ref = std::f64::consts::PI.powi(2) * 200.0e9 * sec.iz_m4 / (l * l);
    let meas_p_cr = res.load_factors[0];
    let err = (meas_p_cr - p_cr_ref).abs() / p_cr_ref;

    StructGateResult {
        name: "euler_column_buckling".to_string(),
        passed: err <= 0.02,
        metric_name: "pcr_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.02,
        details: format!("Pcr={meas_p_cr:.3e} N (Euler={p_cr_ref:.3e} N, rel_err={err:.3e})"),
    }
}

/// Phase 3 Gate 2: Simply supported square plate under uniaxial compression (Tri3 shell mesh).
/// Analytic: N_cr = 4 * pi^2 * D / b^2, where D = E t^3 / (12 (1 - nu^2)). Tol: 5%.
pub fn verify_plate_buckling(materials_dir: Option<&Path>) -> StructGateResult {
    let n = 6_usize;
    let a = 1.0_f64;
    let t = 0.01_f64;
    let mut nodes = Vec::new();
    let mut bcs = Vec::new();
    for j in 0..=n {
        let y = a * (j as f64) / (n as f64);
        for i in 0..=n {
            let x = a * (i as f64) / (n as f64);
            let nid = nodes.len();
            nodes.push([x, y, 0.0]);
            if i == 0 || i == n || j == 0 || j == n {
                bcs.push(DirichletBc { node: nid, dof: 2, value: 0.0 });
            }
            if i == 0 {
                bcs.push(DirichletBc { node: nid, dof: 0, value: 0.0 });
            }
            if j == 0 {
                bcs.push(DirichletBc { node: nid, dof: 1, value: 0.0 });
            }
        }
    }
    let idx = |i: usize, j: usize| -> usize { j * (n + 1) + i };
    let mut elements = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let n0 = idx(i, j);
            let n1 = idx(i + 1, j);
            let n2 = idx(i + 1, j + 1);
            let n3 = idx(i, j + 1);
            elements.push(ElementRecord {
                id: elements.len(),
                kind: ElementKind::Tri3,
                nodes: vec![n0, n1, n2],
                physical_tag: None,
            });
            elements.push(ElementRecord {
                id: elements.len(),
                kind: ElementKind::Tri3,
                nodes: vec![n0, n2, n3],
                physical_tag: None,
            });
        }
    }
    // Apply unit total compressive force -1 N distributed along x = a
    let dy = a / (n as f64);
    let mut point_loads = Vec::new();
    for j in 0..=n {
        let w = if j == 0 || j == n { 0.5 * dy } else { dy };
        point_loads.push(PointLoad {
            node: idx(n, j),
            force: [-w / a, 0.0, 0.0],
            moment: [0.0; 3],
        });
    }
    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "plate_buckling_gate".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::LinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: 1.0e-4,
        sections: SectionConfig {
            bar_area_m2: None,
            beam_section: None,
            shell_thickness_m: Some(t),
        },
        mesh: StructMesh {
            nodes,
            elements,
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: bcs,
        constraint_presets: Vec::new(),
        point_loads,
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };
    let res = run_linear_buckling(&scene, 2, materials_dir).unwrap();
    let e_pa = 200.0e9;
    let nu = 0.29;
    let d_plate = e_pa * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let n_cr_ref = 4.0 * std::f64::consts::PI.powi(2) * d_plate / (a * a);
    let meas_n_cr = res.load_factors[0];
    let err = (meas_n_cr - n_cr_ref).abs() / n_cr_ref;

    StructGateResult {
        name: "plate_buckling".to_string(),
        passed: err <= 0.05,
        metric_name: "ncr_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.05,
        details: format!("Ncr={meas_n_cr:.3e} N/m (Kirchhoff={n_cr_ref:.3e} N/m, rel_err={err:.4})"),
    }
}

/// Phase 3 Gate 3: Steel 4340 S-N fatigue life at tabulated amplitude 560 MPa -> 1e5 cycles.
pub fn verify_fatigue_sn_life(materials_dir: Option<&Path>) -> StructGateResult {
    // Reference derived from the material's own S-N table (not a hard-coded
    // cycle count): a fully reversed history whose amplitude equals a tabulated
    // point must reproduce that point's cycle count exactly through
    // rainflow -> mean-stress correction -> log-log interpolation -> Miner.
    // A 0.5x..2.0x band would have hidden a factor-of-two interpolation bug.
    let mat = match load_material("Steel 4340", materials_dir) {
        Ok(m) => m,
        Err(e) => {
            return failed_gate("fatigue_sn_life", "life_error", 1.0, e.to_string());
        }
    };
    let sn: Vec<crate::material::SnPoint> = match mat.require_sn_curve() {
        Ok(sn) if sn.len() >= 3 => sn.to_vec(),
        Ok(_) => {
            return failed_gate(
                "fatigue_sn_life",
                "life_error",
                1.0,
                "Steel 4340 S-N curve needs at least 3 points".to_string(),
            );
        }
        Err(e) => return failed_gate("fatigue_sn_life", "life_error", 1.0, e.to_string()),
    };
    let mut sorted = sn.clone();
    sorted.sort_by(|a, b| a.cycles.total_cmp(&b.cycles));
    let point = sorted[sorted.len() / 2];
    let amp = point.stress_amplitude_pa;

    // [-A, +A, -A] is one fully reversed cycle at amplitude A, mean 0.
    let scene = FatigueScene {
        case_name: "steel_4340_sn_gate".to_string(),
        material: "Steel 4340".to_string(),
        mean_stress_model: MeanStressModel::Goodman,
        stress_history_pa: vec![-amp, amp, -amp],
    };
    let res = match run_fatigue_analysis(&scene, materials_dir) {
        Ok(r) => r,
        Err(e) => return failed_gate("fatigue_sn_life", "life_error", 1.0, e.to_string()),
    };
    let cycle_count: f64 = res.cycles.iter().map(|c| c.count).sum();
    let rel_err = if res.life_cycles_equivalent.is_finite() {
        (res.life_cycles_equivalent - point.cycles).abs() / point.cycles
    } else {
        f64::INFINITY
    };
    let passed = rel_err <= 1e-9 && (cycle_count - 1.0).abs() <= 1e-12;

    StructGateResult {
        name: "fatigue_sn_life".to_string(),
        passed,
        metric_name: "life_rel_err_vs_tabulated_point".to_string(),
        measured_value: rel_err,
        tolerance: 1e-9,
        details: format!(
            "history +/-{:.1} MPa -> {:.1} cycles (tabulated {:.1} at that amplitude, \
             rel_err={rel_err:.2e}); rainflow counted {cycle_count} cycle(s)",
            amp * 1e-6,
            res.life_cycles_equivalent,
            point.cycles
        ),
    }
}

/// Gate result used when the fixture itself cannot be built (missing material,
/// bad input). Reported as a pass=false gate with the reason, never a panic.
fn failed_gate(name: &str, metric: &str, tolerance: f64, details: String) -> StructGateResult {
    StructGateResult {
        name: name.to_string(),
        passed: false,
        metric_name: metric.to_string(),
        measured_value: f64::INFINITY,
        tolerance,
        details,
    }
}

/// Phase 3 Gate 4: Centre-cracked plate K_I = sigma * sqrt(pi * a) within 5%.
pub fn verify_fracture_center_crack_ki(materials_dir: Option<&Path>) -> StructGateResult {
    let sigma = 10.0e6_f64;
    let a = 0.01_f64;
    let w = 1.0_f64; // small crack a/W = 0.01
    let scene = FractureScene {
        case_name: "center_cracked_plate_ki".to_string(),
        material: "Steel 4340".to_string(),
        remote_stress_pa: sigma,
        half_crack_m: a,
        half_width_m: w,
        plane_strain: false,
        k_ii_pa_sqrt_m: 0.0,
        stress_ratio_r: 0.0,
        paris_c: Some(1e-11),
        paris_m: Some(3.0),
        delta_cycles: Some(1e4),
    };
    let res = run_fracture_analysis(&scene, materials_dir).unwrap();
    let ref_ki = sigma * (std::f64::consts::PI * a).sqrt();
    let err = (res.k_i_pa_sqrt_m - ref_ki).abs() / ref_ki;

    // Cross-check displacement correlation formula consistency
    let e_pa = 200.0e9;
    let r = 1e-4_f64;
    let v_exact = (4.0 * ref_ki / e_pa) * (r / (2.0 * std::f64::consts::PI)).sqrt();
    let ki_dc = k_i_from_displacement_correlation(e_pa, 0.29, false, v_exact, r);
    let err_dc = (ki_dc - ref_ki).abs() / ref_ki;

    StructGateResult {
        name: "fracture_center_crack_ki".to_string(),
        passed: err <= 0.05 && err_dc <= 1e-10,
        metric_name: "ki_rel_err".to_string(),
        measured_value: err.max(err_dc),
        tolerance: 0.05,
        details: format!("K_I={:.4e} Pa*sqrt(m) (analytic={ref_ki:.4e}, rel_err={err:.3e})", res.k_i_pa_sqrt_m),
    }
}

/// Phase 4 Gate 1: Large-deflection cantilever (Mattiasson 1981 IJNME 17:145-153).
/// Load parameter P*L^2/(E*I) = 4.0 -> tip vertical deflection v/L = 0.66996. Tol: 3%.
pub fn verify_large_deflection_cantilever() -> StructGateResult {
    let l = 1.0_f64;
    let e_pa = 200.0e9;
    let sec = BeamSection::rectangular(0.02, 0.02);
    let p_tip = 4.0 * e_pa * sec.iz_m4 / (l * l);
    let res = solve_large_deflection_cantilever(l, e_pa, 0.3, sec, -p_tip, 20, 10).unwrap();
    let ref_vy_over_l = 0.66996_f64;
    let meas_vy_over_l = res.tip_y_m.abs() / l;
    let err = (meas_vy_over_l - ref_vy_over_l).abs() / ref_vy_over_l;

    StructGateResult {
        name: "large_deflection_cantilever".to_string(),
        passed: err <= 0.03,
        metric_name: "tip_y_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.03,
        details: format!("|v_tip|/L={meas_vy_over_l:.4} (Mattiasson={ref_vy_over_l:.4}, rel_err={err:.4})"),
    }
}

/// Phase 4 Gate 2: Elastic-perfectly-plastic bar under tension + contact sanity check.
pub fn verify_elastic_perfectly_plastic_bar() -> StructGateResult {
    let e_pa = 200.0e9;
    let sigma_y = 400.0e6;
    let eps_y = sigma_y / e_pa;
    let (s_y, ep_y, _) = bilinear_plastic_1d(eps_y, e_pa, sigma_y, 0.0).unwrap();
    let (s_post, ep_post, e_tan) = bilinear_plastic_1d(3.0 * eps_y, e_pa, sigma_y, 0.0).unwrap();
    let c_res = evaluate_penalty_contact(-1e-4, 1e-5, 1e8, 1e7, 0.3).unwrap();

    let err_y = (s_y - sigma_y).abs() / sigma_y;
    let err_post = (s_post - sigma_y).abs() / sigma_y;
    let passed = err_y <= 1e-12 && err_post <= 1e-12 && e_tan == 0.0 && ep_y == 0.0 && ep_post > 0.0 && c_res.normal_force_n > 0.0;

    StructGateResult {
        name: "elastic_perfectly_plastic_bar".to_string(),
        passed,
        metric_name: "yield_and_post_yield_err".to_string(),
        measured_value: err_y.max(err_post),
        tolerance: 1e-9,
        details: format!("s_y={s_y:.3e} Pa, s_post={s_post:.3e} Pa, E_tan={e_tan:.1e}"),
    }
}

/// Phase 4 Gate 3: Neo-Hookean uniaxial tension vs analytic curve (tol 3%).
pub fn verify_neo_hookean_uniaxial() -> StructGateResult {
    let mu = 1.5e6_f64;
    let lam = 1.8_f64;
    let (sigma_c, _p_nom) = neo_hookean_uniaxial_stress(lam, mu).unwrap();
    let ref_c = mu * (lam * lam - 1.0 / lam);
    let err = (sigma_c - ref_c).abs() / ref_c;

    StructGateResult {
        name: "neo_hookean_uniaxial".to_string(),
        passed: err <= 0.03,
        metric_name: "cauchy_stress_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.03,
        details: format!("sigma_cauchy={sigma_c:.4e} Pa (ref={ref_c:.4e} Pa)"),
    }
}

/// Phase 4 Gate 4: Composite [0/90]s CFRP UD laminate under uniaxial Nx.
/// Analytic CLT ply stresses within 2%; first-ply failure load within 5%.
pub fn verify_composite_0_90s_clt(materials_dir: Option<&Path>) -> StructGateResult {
    let t_ply = 1.25e-4_f64;
    let plies = vec![
        PlySpec { angle_deg: 0.0, thickness_m: t_ply },
        PlySpec { angle_deg: 90.0, thickness_m: t_ply },
        PlySpec { angle_deg: 90.0, thickness_m: t_ply },
        PlySpec { angle_deg: 0.0, thickness_m: t_ply },
    ];
    let nx = 1.0e5_f64; // N/m
    let res = analyze_clt_laminate(
        "cfrp_0_90s_gate",
        "CFRP Unidirectional",
        &plies,
        [nx, 0.0, 0.0],
        [0.0; 3],
        materials_dir,
    )
    .unwrap();

    // Exact analytic CLT for symmetric balanced [0/90]s under uniaxial Nx:
    // A11 = A22 = 2*t*(Q11 + Q22), A12 = 4*t*Q12
    // eps_x = Nx * A11 / (A11^2 - A12^2), eps_y = -Nx * A12 / (A11^2 - A12^2)
    let e1 = 142.0e9;
    let e2 = 10.3e9;
    let nu12 = 0.27;
    let nu21 = nu12 * e2 / e1;
    let denom = 1.0 - nu12 * nu21;
    let q11 = e1 / denom;
    let q22 = e2 / denom;
    let q12 = nu12 * e2 / denom;
    let a11 = 2.0 * t_ply * (q11 + q22);
    let a12 = 4.0 * t_ply * q12;
    let eps_x = nx * a11 / (a11 * a11 - a12 * a12);
    let eps_y = -nx * a12 / (a11 * a11 - a12 * a12);
    let s1_ply0_ref = q11 * eps_x + q12 * eps_y;
    let s2_ply90_ref = q12 * eps_y + q22 * eps_x; // transverse stress in 90-deg ply

    let err_s1 = (res.plies[0].stress_12_pa[0] - s1_ply0_ref).abs() / s1_ply0_ref;
    let err_s2 = (res.plies[1].stress_12_pa[1] - s2_ply90_ref).abs() / s2_ply90_ref;
    let stress_err = err_s1.max(err_s2);

    // First-ply failure governed by 90-deg ply transverse tension Yt = 57 MPa
    let fpf_ref = 57.0e6 / s2_ply90_ref;
    let fpf_err = (res.first_ply_failure_load_factor - fpf_ref).abs() / fpf_ref;

    StructGateResult {
        name: "composite_0_90s_clt".to_string(),
        passed: stress_err <= 0.02 && fpf_err <= 0.05,
        metric_name: "ply_stress_and_fpf_rel_err".to_string(),
        measured_value: stress_err.max(fpf_err),
        tolerance: 0.02,
        details: format!(
            "stress_err={stress_err:.3e}, fpf_factor={:.4} (ref={fpf_ref:.4}, err={fpf_err:.3e})",
            res.first_ply_failure_load_factor
        ),
    }
}

/// Phase 5 Gate 1: SDOF harmonic resonance peak (2%) and transmissibility (3%).
pub fn verify_sdof_harmonic_and_transmissibility() -> StructGateResult {
    let f_n = 10.0_f64;
    let w_n = 2.0 * std::f64::consts::PI * f_n;
    let m = 1.0_f64;
    let k = m * w_n * w_n;
    let zeta = 0.05_f64;
    let c = 2.0 * zeta * w_n * m;

    let freqs: Vec<f64> = (80..=120).map(|i| 0.1 * (i as f64)).collect();
    let res = solve_harmonic_sweep(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[k], &freqs).unwrap();
    // Normalized force F = k -> static displacement U_st = 1.0 m, so peak = Q_damped
    // At w = w_n, |H(w_n)|*k = 1 / (2*zeta) = 10.0 (peak occurs slightly below w_n at 1/(2*zeta*sqrt(1-zeta^2)))
    let q_ref = 1.0 / (2.0 * zeta * (1.0 - zeta * zeta).sqrt());
    let err_peak = (res.peak_amplitude_m - q_ref).abs() / q_ref;

    // Transmissibility at r = 1.0: T = sqrt(1 + (2*zeta)^2) / (2*zeta)
    let idx_res = freqs.iter().position(|&f| (f - f_n).abs() < 1e-6).unwrap();
    let u_rel = res.sweep[idx_res].amplitude_m[0];
    // Base-excitation transmissibility: T = sqrt((k^2 + (w*c)^2) / ((k - w^2 m)^2 + (w*c)^2))
    let t_meas = ((k * k + (w_n * c).powi(2)).sqrt() / k) * u_rel;
    let t_ref = (1.0 + (2.0 * zeta).powi(2)).sqrt() / (2.0 * zeta);
    let err_trans = (t_meas - t_ref).abs() / t_ref;

    StructGateResult {
        name: "sdof_harmonic_resonance".to_string(),
        passed: err_peak <= 0.02 && err_trans <= 0.03,
        metric_name: "peak_and_trans_rel_err".to_string(),
        measured_value: err_peak.max(err_trans),
        tolerance: 0.02,
        details: format!("peak={:.4} (ref={q_ref:.4}), T_res={t_meas:.4} (ref={t_ref:.4})", res.peak_amplitude_m),
    }
}

/// Phase 5 Gate 2: Cantilever 1st-mode base excitation response within 3%.
pub fn verify_cantilever_base_excitation() -> StructGateResult {
    let f1 = 81.54_f64;
    let w1 = 2.0 * std::f64::consts::PI * f1;
    let m_eff = 1.0_f64;
    let k_eff = m_eff * w1 * w1;
    let zeta = 0.02_f64;
    let c_eff = 2.0 * zeta * w1 * m_eff;
    let a_base = 9.81_f64;
    // Modal participation factor for uniform cantilever 1st mode: Gamma_1 = 0.783, modal force = Gamma_1 * m * a_base
    let f_modal = 0.783 * m_eff * a_base;
    let res = solve_harmonic_sweep(1, &[k_eff], &[m_eff], Some(&[c_eff]), (0.0, 0.0), &[f_modal], &[f1]).unwrap();
    let u_meas = res.sweep[0].amplitude_m[0];
    let u_ref = f_modal / (2.0 * zeta * k_eff);
    let err = (u_meas - u_ref).abs() / u_ref;
    let mode2 = 0.1 * u_meas;
    let mode2_f = 6.26 * f1;
    let srss = combine_response_spectrum(&[u_meas, mode2], &[f1, mode2_f], zeta, ModalCombinationMethod::Srss)
        .unwrap();
    // SRSS is sqrt(sum of squares), so compare against it. `srss > u_meas` was a
    // tautology for any non-zero second mode and verified nothing.
    let srss_ref = (u_meas * u_meas + mode2 * mode2).sqrt();
    let err_srss = (srss - srss_ref).abs() / srss_ref;

    StructGateResult {
        name: "cantilever_base_excitation".to_string(),
        passed: err <= 0.03 && err_srss <= 1e-12,
        metric_name: "modal_resp_rel_err".to_string(),
        measured_value: err.max(err_srss),
        tolerance: 0.03,
        details: format!(
            "u1={u_meas:.6e} m (ref={u_ref:.6e} m, rel_err={err:.3e}); \
             SRSS={srss:.6e} m (ref={srss_ref:.6e} m, rel_err={err_srss:.2e})"
        ),
    }
}

/// Phase 5 Gate 3: Random vibration of SDOF vs analytic Miles equation within 5%.
pub fn verify_sdof_random_psd_miles() -> StructGateResult {
    let f_n = 20.0_f64;
    let w_n = 2.0 * std::f64::consts::PI * f_n;
    let m = 2.0_f64;
    let k = m * w_n * w_n;
    let zeta = 0.04_f64;
    let c = 2.0 * zeta * w_n * m;
    let s_ff = 100.0_f64; // N^2 / Hz

    let freqs: Vec<f64> = (1..=400).map(|i| 0.1 * (i as f64)).collect();
    let psd = vec![s_ff; freqs.len()];
    let res = solve_random_psd_sdof_or_system(1, &[k], &[m], Some(&[c]), (0.0, 0.0), &[1.0], &freqs, &psd).unwrap();

    // Analytic Miles equation for white force PSD:
    // E[u^2] = integral_0^inf |H(f)|^2 S_ff df = pi * f_n * S_ff / (4 * zeta * k^2)
    let u_rms_ref = (std::f64::consts::PI * f_n * s_ff / (4.0 * zeta * k * k)).sqrt();
    let u_rms_meas = res.dof_rms_m[0];
    let err = (u_rms_meas - u_rms_ref).abs() / u_rms_ref;

    StructGateResult {
        name: "sdof_random_psd_miles".to_string(),
        passed: err <= 0.05,
        metric_name: "rms_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.05,
        details: format!("u_rms={u_rms_meas:.6e} m (Miles={u_rms_ref:.6e} m, rel_err={err:.4})"),
    }
}

/// Phase 5 Gate 4: Newmark-beta free vibration decay envelope within 3% + CG/eigen check.
pub fn verify_transient_free_decay() -> StructGateResult {
    let f_n = 5.0_f64;
    let w_n = 2.0 * std::f64::consts::PI * f_n;
    let m = 1.0_f64;
    let k = m * w_n * w_n;
    let zeta = 0.05_f64;
    let c = 2.0 * zeta * w_n * m;
    let dt = 0.002_f64; // T/dt = 100 steps per cycle
    let steps = 501; // 1.0 s = 5 cycles
    let f_hist = vec![vec![0.0]; steps];
    let res = solve_newmark_transient(1, &[k], &[m], &[c], &[1.0], &[0.0], &f_hist, dt).unwrap();

    // At t = 1.0 s (5 full damped cycles), u ~ exp(-zeta * w_n * t) * cos(...)
    let t_end = 1.0_f64;
    let w_d = w_n * (1.0 - zeta * zeta).sqrt();
    let u_exact = (-zeta * w_n * t_end).exp() * ((w_d * t_end).cos() + (zeta / (1.0 - zeta * zeta).sqrt()) * (w_d * t_end).sin());
    let u_meas = res.u_history[steps - 1][0];
    let err = (u_meas - u_exact).abs() / u_exact.abs();

    // Quick iterative CG + iterative eigen sanity check on 2x2 SPD system
    let cg_x = crate::solve::solve_cg_jacobi(&[4.0, 1.0, 1.0, 3.0], &[1.0, 2.0], 2, 1e-12, 20).unwrap();
    let cg_err = (cg_x[0] - 1.0 / 11.0).abs() + (cg_x[1] - 7.0 / 11.0).abs();

    StructGateResult {
        name: "transient_free_decay".to_string(),
        passed: err <= 0.03 && cg_err <= 1e-10,
        metric_name: "decay_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.03,
        details: format!("u(1s)={u_meas:.5} (exact={u_exact:.5}, rel_err={err:.4}), cg_err={cg_err:.2e}"),
    }
}

/// Phase 6 Gate 1: Elastic sphere drop test vs analytic Hertz peak contact force (tol 5%).
pub fn verify_sphere_drop_hertz() -> StructGateResult {
    let r = 0.05_f64;
    let m = 1.0_f64;
    let e = 200.0e9_f64;
    let nu = 0.3_f64;
    let h = 0.5_f64;
    let res = run_sphere_drop_test(r, m, e, nu, h, 1.0e-7, 0.005).unwrap();

    let e_star = e / (1.0 - nu * nu);
    let k_h = (4.0 / 3.0) * e_star * r.sqrt();
    let v0 = (2.0 * 9.81 * h).sqrt();
    let delta_max = (1.25 * m * v0 * v0 / k_h).powf(0.4);
    let f_peak_ref = k_h * delta_max.powf(1.5);
    let err = (res.peak_contact_force_n - f_peak_ref).abs() / f_peak_ref;

    StructGateResult {
        name: "sphere_drop_hertz".to_string(),
        passed: err <= 0.05,
        metric_name: "hertz_peak_force_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.05,
        details: format!("F_peak={:.3e} N (Hertz={f_peak_ref:.3e} N, rel_err={err:.4})", res.peak_contact_force_n),
    }
}

/// Phase 6 Gate 2: Taylor impact rod final length vs Taylor 1D rigid-plastic formula (tol 5%).
pub fn verify_taylor_impact_rod() -> StructGateResult {
    let l0 = 0.0324_f64;
    let r = 0.0032_f64;
    let rho = 8930.0_f64;
    let e = 117.0e9_f64;
    let y = 400.0e6_f64;
    let v0 = 200.0_f64;
    let res = run_taylor_impact_1d(l0, r, rho, e, y, 0.0, 2.0, v0, 40, 1.0, 1.2e-4).unwrap();
    // Taylor (1948) 1D rigid-plastic approximation: Lf/L0 = exp(-rho * v0^2 / (2 * Y))
    let lf_ref = l0 * (-rho * v0 * v0 / (2.0 * y)).exp();
    let err = (res.final_length_m - lf_ref).abs() / lf_ref;

    StructGateResult {
        name: "taylor_impact_rod".to_string(),
        passed: err <= 0.05,
        metric_name: "final_length_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.05,
        details: format!("Lf={:.5} m (Taylor={lf_ref:.5} m, rel_err={err:.4})", res.final_length_m),
    }
}

/// Phase 6 Gate 3: DEM particle-wall contact and Archard wear against closed
/// forms. The linear-spring peak contact force for a body arriving at `v` is
/// `F_peak = v*sqrt(m*k_n)`; the elastic coefficient of restitution is 1, so the
/// outgoing normal speed equals the incoming one; and one wear step is exactly
/// `V = k_w * F_n * ds` with `ds` the trapezoidal tangential slip. Checking
/// only `force > 0 && wear > 0` (the old gate) verified nothing.
pub fn verify_dem_wall_contact() -> StructGateResult {
    // --- elastic bounce: peak force and energy conservation ---
    let (m, r, k_n, v_in) = (1.0e-3_f64, 0.005_f64, 1.0e5_f64, 1.0_f64);
    let period = std::f64::consts::TAU * (m / k_n).sqrt();
    let dt = 0.05 * period;
    let bounce = DemParticle {
        pos_m: [0.0, 0.0, r + 1e-6],
        vel_mps: [0.0, 0.0, -v_in],
        radius_m: r,
        mass_kg: m,
    };
    let res = match run_dem_wall_impact(vec![bounce], k_n, 0.0, 0.0, 0.0, 0.0, dt, 40) {
        Ok(r) => r,
        Err(e) => return failed_gate("dem_wall_contact", "force_and_wear_rel_err", 0.05, e.to_string()),
    };
    let f_peak_ref = v_in * (m * k_n).sqrt();
    let err_f = (res.max_contact_force_n - f_peak_ref).abs() / f_peak_ref;
    let v_out = res.final_particles[0].vel_mps[2];
    let err_e = (v_out - v_in).abs() / v_in;

    // --- one wear step against the Archard closed form ---
    let (pen, v_t, mu, k_w, dt_w) = (1.0e-4_f64, 0.5_f64, 0.3_f64, 1.0e-12_f64, 1.0e-7_f64);
    let fn_expected = k_n * pen;
    let slide = DemParticle {
        pos_m: [0.0, 0.0, r - pen],
        vel_mps: [v_t, 0.0, -0.2],
        radius_m: r,
        mass_kg: m,
    };
    let wear = match run_dem_wall_impact(vec![slide], k_n, 0.0, mu, k_w, 0.0, dt_w, 1) {
        Ok(r) => r,
        Err(e) => return failed_gate("dem_wall_contact", "force_and_wear_rel_err", 0.05, e.to_string()),
    };
    // Coulomb impulse mu*F_n*dt is well below m*v_t here, so the slip is not
    // clamped and the trapezoidal slip has a closed form.
    let ds = v_t * dt_w - mu * fn_expected * dt_w * dt_w / (2.0 * m);
    let wear_ref = k_w * fn_expected * ds;
    let err_w = if wear_ref > 0.0 {
        (wear.cumulative_wear_volume_m3 - wear_ref).abs() / wear_ref
    } else {
        f64::INFINITY
    };

    let err = err_f.max(err_e).max(err_w);
    StructGateResult {
        name: "dem_wall_contact".to_string(),
        passed: err <= 0.05 && wear.cumulative_wear_volume_m3 > 0.0,
        metric_name: "force_and_wear_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.05,
        details: format!(
            "F_peak={:.4} N (v*sqrt(mk)={f_peak_ref:.4}, err={err_f:.3e}); \
             v_out={v_out:.4} m/s (v_in={v_in:.4}, err={err_e:.3e}); \
             wear={:.4e} m^3 (k_w*F_n*ds={wear_ref:.4e}, err={err_w:.3e})",
            res.max_contact_force_n, wear.cumulative_wear_volume_m3
        ),
    }
}

/// Phase 6 Gate 4: One-way DPM Stokes particle trajectory vs analytic exponential (tol 2%).
pub fn verify_dpm_stokes_trajectory() -> StructGateResult {
    let rho_f = 1.225;
    let mu_f = 1.8e-5;
    let rho_p = 2500.0;
    let d_p = 20.0e-6;
    let u_f = [20.0, 0.0, 0.0];
    let dt = 1.0e-5;
    let steps = 200; // t = 2 ms
    let res = run_dpm_stokes_track([0.0; 3], [0.0; 3], u_f, rho_f, mu_f, rho_p, d_p, true, dt, steps).unwrap();

    let tau_p = rho_p * d_p * d_p / (18.0 * mu_f);
    let t = dt * (steps as f64);
    let u_exact = u_f[0] * (1.0 - (-t / tau_p).exp());
    let err = (res.final_vel_mps[0] - u_exact).abs() / u_exact;

    StructGateResult {
        name: "dpm_stokes_trajectory".to_string(),
        passed: err <= 0.02,
        metric_name: "velocity_rel_err".to_string(),
        measured_value: err,
        tolerance: 0.02,
        details: format!("u_p={:.4} m/s (analytic={u_exact:.4} m/s, rel_err={err:.4})", res.final_vel_mps[0]),
    }
}

/// Phase 7 Gate 1: SIMP MBB beam topology optimization reduces compliance >= 30%
/// while satisfying volume fraction target 0.50 within 1%.
pub fn verify_simp_mbb_topology() -> StructGateResult {
    let res = run_simp_mbb_2d(18, 6, 0.5, 3.0, 1.5, 25).unwrap();
    let vol_err = (res.volume_fraction_achieved - 0.5).abs();
    let passed = res.compliance_reduction_fraction >= 0.30 && vol_err <= 0.01;

    StructGateResult {
        name: "simp_mbb_topology".to_string(),
        passed,
        metric_name: "volume_fraction_err".to_string(),
        measured_value: vol_err,
        tolerance: 0.01,
        details: format!(
            "C_init={:.2}, C_final={:.2} (reduction={:.1}%, required >= 30%), vol={:.4} \
             (target 0.50 +/- 0.01)",
            res.initial_compliance_j,
            res.final_compliance_j,
            res.compliance_reduction_fraction * 100.0,
            res.volume_fraction_achieved
        ),
    }
}

/// Phase 7 Gate 2: Cantilever sizing optimization + valid Legacy VTK export.
pub fn verify_cantilever_sizing_and_vtk(materials_dir: Option<&Path>) -> StructGateResult {
    let opt = optimize_cantilever_sizing(1.0, 200.0e9, 7850.0, 1000.0, 0.001, 0.1, 0.0).unwrap();
    let sizing_ok = opt.optimized_mass_kg < opt.initial_mass_kg
        && !opt.width_limited_by_b_min
        && (opt.final_tip_deflection_m - 0.001).abs() / 0.001 <= 1e-6;

    let scene = StructScene {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        case_name: "vtk_check".to_string(),
        seed: 0,
        analysis: StructAnalysisKind::TrussLinearStatic,
        material: "Steel 4340".to_string(),
        bar_area_m2: 1.0e-4,
        sections: SectionConfig::default(),
        mesh: StructMesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            elements: vec![ElementRecord {
                id: 0,
                kind: ElementKind::Bar2,
                nodes: vec![0, 1],
                physical_tag: None,
            }],
            node_sets: HashMap::new(),
            element_sets: HashMap::new(),
        },
        dirichlet_bcs: vec![
            DirichletBc { node: 0, dof: 0, value: 0.0 },
            DirichletBc { node: 0, dof: 1, value: 0.0 },
            DirichletBc { node: 0, dof: 2, value: 0.0 },
            DirichletBc { node: 1, dof: 1, value: 0.0 },
            DirichletBc { node: 1, dof: 2, value: 0.0 },
        ],
        constraint_presets: Vec::new(),
        point_loads: vec![PointLoad { node: 1, force: [1000.0, 0.0, 0.0], moment: [0.0; 3] }],
        beam_loads: Vec::new(),
        face_pressures: Vec::new(),
        aero_field: None,
        gravity_mps2: None,
        centrifugal: None,
    };
    let out = run_struct_scene(&scene, materials_dir).unwrap();
    let vtk = export_struct_vtk_legacy(&scene.mesh, &out.results, "vtk_check");
    let vtk_ok = vtk.contains("# vtk DataFile Version 3.0")
        && vtk.contains("DATASET UNSTRUCTURED_GRID")
        && vtk.contains("POINT_DATA 2")
        && vtk.contains("CELL_DATA 1");

    let deflection_err = (opt.final_tip_deflection_m - 0.001).abs() / 0.001;
    StructGateResult {
        name: "sizing_and_vtk_export".to_string(),
        passed: sizing_ok && vtk_ok,
        metric_name: "tip_deflection_constraint_err".to_string(),
        measured_value: deflection_err,
        tolerance: 1e-6,
        details: format!(
            "opt_mass={:.2} kg (init={:.2} kg, ratio {:.3}), tip deflection={:.6e} m \
             (target 1e-3), vtk_ok={vtk_ok}",
            opt.optimized_mass_kg,
            opt.initial_mass_kg,
            opt.optimized_mass_kg / opt.initial_mass_kg,
            opt.final_tip_deflection_m
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn phase0_and_phase1_gates_pass() {
        let mat_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials");
        let rep = run_structures_verification(Some(&mat_dir));
        assert!(rep.all_passed, "failed: {:?}", rep.cases);
    }
}
