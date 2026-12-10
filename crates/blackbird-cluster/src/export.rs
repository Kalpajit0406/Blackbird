//! Standard HPC case export (SU2 `.cfg` + `.su2` mesh stub) for clusters.

use std::fmt::Write as _;

pub fn export_su2_case(case_name: &str, mach: f64, reynolds: f64, aoa_deg: f64) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "% Blackbird HPC Export: {case_name}");
    let _ = writeln!(out, "SOLVER= RANS");
    let _ = writeln!(out, "KIND_TURB_MODEL= SST");
    let _ = writeln!(out, "MACH_NUMBER= {mach:.6}");
    let _ = writeln!(out, "AOA= {aoa_deg:.6}");
    let _ = writeln!(out, "REYNOLDS_NUMBER= {reynolds:.2}");
    let _ = writeln!(out, "OUTPUT_FILES= (RESTART, PARAVIEW)");
    out
}
