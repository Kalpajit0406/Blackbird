//! CAD C1 (STEP AP203/AP214/AP242 import) & C6 (B-rep editing) via external
//! CLI processes (`freecadcmd` or `gmsh`), never linked into Blackbird.

use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::{CadError, CadUnits, ValidatedMesh, load_and_validate_mesh};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepConverter {
    FreeCadCmd,
    Gmsh,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BrepEditOp {
    Fillet { radius_m: f64 },
    Chamfer { distance_m: f64 },
    Shell { thickness_m: f64 },
    BooleanUnion { tool_step: String },
    BooleanCut { tool_step: String },
}

/// Validates STEP header (`ISO-10303-21;`) and rejects proprietary CATIA files
/// with instructions to export STEP AP242.
pub fn validate_step_header(step_path: &Path) -> Result<String, CadError> {
    let ext = step_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "catpart" || ext == "catproduct" {
        return Err(CadError::UnsupportedFormat(format!(
            "'{ext}' is not supported; export STEP AP242 (.step/.stp) from CATIA"
        )));
    }
    if ext != "step" && ext != "stp" {
        return Err(CadError::UnsupportedFormat(format!(
            "expected .step or .stp file, got '{ext}'"
        )));
    }
    let raw = std::fs::read_to_string(step_path).map_err(|source| CadError::Io {
        path: step_path.display().to_string(),
        source,
    })?;
    if !raw.contains("ISO-10303-21;") {
        return Err(CadError::Parse {
            path: step_path.display().to_string(),
            message: "missing ISO-10303-21 STEP header".to_string(),
        });
    }
    let schema = if raw.contains("AP242") {
        "AP242"
    } else if raw.contains("AP214") {
        "AP214"
    } else if raw.contains("AP203") {
        "AP203"
    } else {
        "STEP"
    };
    Ok(schema.to_string())
}

/// C1: Imports a STEP file by tessellating it to STL via an external CLI
/// (`freecadcmd` or `gmsh`), then running mandatory `load_and_validate_mesh`.
pub fn import_step_external(
    step_path: &Path,
    out_stl: &Path,
    units: CadUnits,
    converter: StepConverter,
) -> Result<ValidatedMesh, CadError> {
    let _schema = validate_step_header(step_path)?;
    match converter {
        StepConverter::Gmsh => {
            let out = Command::new("gmsh")
                .arg(step_path)
                .arg("-2")
                .arg("-format")
                .arg("stl")
                .arg("-o")
                .arg(out_stl)
                .output()
                .map_err(|e| CadError::Parse {
                    path: step_path.display().to_string(),
                    message: format!(
                        "external 'gmsh' CLI unavailable ({e}); install Gmsh and add to PATH"
                    ),
                })?;
            if !out.status.success() {
                return Err(CadError::Parse {
                    path: step_path.display().to_string(),
                    message: format!(
                        "gmsh STEP tessellation failed: {}",
                        String::from_utf8_lossy(&out.stderr)
                    ),
                });
            }
        }
        StepConverter::FreeCadCmd => {
            let py = format!(
                "import Part, Mesh\nshape = Part.read(r'{}')\nmesh = Mesh.Mesh()\nmesh.addFacets(shape.tessellate(0.05))\nmesh.write(r'{}')\n",
                step_path.display(),
                out_stl.display()
            );
            let script_path = out_stl.with_extension("tessellate.py");
            std::fs::write(&script_path, py).map_err(|source| CadError::Io {
                path: script_path.display().to_string(),
                source,
            })?;
            let out = Command::new("freecadcmd")
                .arg(&script_path)
                .output()
                .map_err(|e| CadError::Parse {
                    path: step_path.display().to_string(),
                    message: format!(
                        "external 'freecadcmd' CLI unavailable ({e}); install FreeCAD and add to PATH"
                    ),
                })?;
            if !out.status.success() {
                return Err(CadError::Parse {
                    path: step_path.display().to_string(),
                    message: format!(
                        "freecadcmd STEP tessellation failed: {}",
                        String::from_utf8_lossy(&out.stderr)
                    ),
                });
            }
        }
    }
    load_and_validate_mesh(out_stl, units)
}

/// Builds the external FreeCAD Python script for a C6 B-rep editing operation
/// after validating parameters.
pub fn build_brep_edit_script(
    in_step: &Path,
    out_step: &Path,
    op: &BrepEditOp,
) -> Result<String, CadError> {
    let body = match op {
        BrepEditOp::Fillet { radius_m } => {
            if !radius_m.is_finite() || *radius_m <= 0.0 {
                return Err(CadError::InvalidBody(
                    "fillet radius_m must be finite and positive".into(),
                ));
            }
            let r_mm = radius_m * 1000.0;
            format!("res = shape.makeFillet({r_mm}, shape.Edges)")
        }
        BrepEditOp::Chamfer { distance_m } => {
            if !distance_m.is_finite() || *distance_m <= 0.0 {
                return Err(CadError::InvalidBody(
                    "chamfer distance_m must be finite and positive".into(),
                ));
            }
            let d_mm = distance_m * 1000.0;
            format!("res = shape.makeChamfer({d_mm}, shape.Edges)")
        }
        BrepEditOp::Shell { thickness_m } => {
            if !thickness_m.is_finite() || *thickness_m <= 0.0 {
                return Err(CadError::InvalidBody(
                    "shell thickness_m must be finite and positive".into(),
                ));
            }
            let t_mm = thickness_m * 1000.0;
            format!("res = shape.makeThickness([], {t_mm}, 1e-3)")
        }
        BrepEditOp::BooleanUnion { tool_step } => {
            format!("tool = Part.read(r'{tool_step}')\nres = shape.fuse(tool)")
        }
        BrepEditOp::BooleanCut { tool_step } => {
            format!("tool = Part.read(r'{tool_step}')\nres = shape.cut(tool)")
        }
    };
    Ok(format!(
        "import Part\nshape = Part.read(r'{}')\n{body}\nres.exportStep(r'{}')\n",
        in_step.display(),
        out_step.display()
    ))
}

/// C6: Executes a B-rep editing operation via external `freecadcmd` (Option A,
/// never linking a GPL/LGPL CAD kernel).
pub fn edit_brep_external(
    in_step: &Path,
    out_step: &Path,
    op: &BrepEditOp,
) -> Result<(), CadError> {
    let _ = validate_step_header(in_step)?;
    let script = build_brep_edit_script(in_step, out_step, op)?;
    let script_path = out_step.with_extension("brep_edit.py");
    std::fs::write(&script_path, script).map_err(|source| CadError::Io {
        path: script_path.display().to_string(),
        source,
    })?;
    let out = Command::new("freecadcmd")
        .arg(&script_path)
        .output()
        .map_err(|e| CadError::Parse {
            path: in_step.display().to_string(),
            message: format!(
                "external 'freecadcmd' CLI unavailable ({e}); install FreeCAD and add to PATH"
            ),
        })?;
    if !out.status.success() {
        return Err(CadError::Parse {
            path: in_step.display().to_string(),
            message: format!(
                "freecadcmd B-rep edit failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_step_header_and_rejects_catia() {
        let dir = std::env::temp_dir().join("blackbird_step_test");
        let _ = std::fs::create_dir_all(&dir);
        let cat = dir.join("wing.CATPart");
        std::fs::write(&cat, "dummy").unwrap();
        let err = validate_step_header(&cat).unwrap_err();
        assert!(err.to_string().contains("AP242"));

        let stp = dir.join("box.step");
        std::fs::write(&stp, "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nEND-ISO-10303-21;\n").unwrap();
        assert_eq!(validate_step_header(&stp).unwrap(), "AP242");
    }

    #[test]
    fn brep_edit_script_validates_parameters() {
        let bad = build_brep_edit_script(
            Path::new("a.step"),
            Path::new("b.step"),
            &BrepEditOp::Fillet { radius_m: -0.01 },
        );
        assert!(matches!(bad, Err(CadError::InvalidBody(_))));

        let ok = build_brep_edit_script(
            Path::new("a.step"),
            Path::new("b.step"),
            &BrepEditOp::Fillet { radius_m: 0.005 },
        )
        .unwrap();
        assert!(ok.contains("makeFillet(5"));
    }
}
