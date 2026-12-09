//! Canonical verification harness for `blackbird-structures`.
//! Phase 0 gate: 10-bar planar truss (Haftka & Gürdal / Venkayya topology)
//! with displacements within 1% and reactions within 1e-6 relative.

use std::collections::HashMap;
use std::path::Path;

use blackbird_core::scene::CURRENT_SCHEMA_VERSION;
use serde::{Deserialize, Serialize};

use crate::assemble::DirichletBc;
use crate::assemble::PointLoad;
use crate::mesh::{ElementKind, ElementRecord, StructMesh};
use crate::recover::{StructAnalysisKind, StructScene, run_struct_scene};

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

/// Runs all enabled `blackbird-structures` verification gates.
pub fn run_structures_verification(materials_dir: Option<&Path>) -> StructVerificationReport {
    let cases = vec![verify_ten_bar_truss(materials_dir)];
    let all_passed = cases.iter().all(|c| c.passed);
    StructVerificationReport { all_passed, cases }
}

/// Classic 10-bar truss (Haftka & Gürdal, *Elements of Structural Optimization*,
/// 3rd ed., Fig. 3.1 topology) in SI units:
/// `L = 1.0 m`, `A = 1e-4 m^2`, `E = 68.9 GPa` (`Al 6061-T6`), `P = 1000 N`
/// downward at lower chord nodes 1 and 3.
pub fn verify_ten_bar_truss(materials_dir: Option<&Path>) -> StructGateResult {
    let l = 1.0_f64;
    let nodes = vec![
        [2.0 * l, l, 0.0], // 0 (top tip)
        [2.0 * l, 0.0, 0.0], // 1 (bottom tip, loaded)
        [l, l, 0.0],       // 2 (top mid)
        [l, 0.0, 0.0],     // 3 (bottom mid, loaded)
        [0.0, l, 0.0],     // 4 (top wall, fixed)
        [0.0, 0.0, 0.0],   // 5 (bottom wall, fixed)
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
    // Planar truss in XY plane: restrain uz on all nodes, ux/uy on wall nodes 4 & 5.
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
        mesh,
        dirichlet_bcs,
        point_loads,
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

    // Reaction equilibrium: R_sum + F_applied == 0
    let fy_total = out.results.applied_load_sum_n[1]; // -2000 N
    let ry_err = (out.results.reaction_sum_n[1] + fy_total).abs() / fy_total.abs();
    let rx_err = out.results.reaction_sum_n[0].abs() / fy_total.abs();
    let reaction_rel_err = ry_err.max(rx_err);

    // Analytic / flexibility-method reference for uniform 10-bar truss
    // (L=1 m, A=1e-4 m^2, E=68.9 GPa, P=1000 N at lower-chord nodes 1 & 3):
    // Dimensionless tip deflection uy1 * (E*A)/(P*L) = -10.943263848396755.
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn phase0_ten_bar_truss_gate_passes() {
        let mat_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials");
        let rep = run_structures_verification(Some(&mat_dir));
        assert!(rep.all_passed, "failed: {:?}", rep.cases);
    }
}
