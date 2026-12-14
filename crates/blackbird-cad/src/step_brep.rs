//! CAD C1 (STEP AP203/AP214/AP242 import) & C6 (B-rep editing) via external
//! CLI processes (`freecadcmd` or `gmsh`), never linked into Blackbird.
//!
//! Status: **draft**. The STEP header reader, the parameter validation and the
//! generated scripts are unit-tested, and the Gmsh import path is exercised
//! end to end against the checked-in unit-box fixture
//! (`tests/fixtures/unit_box.step`) wherever a `gmsh` binary is on PATH;
//! without one the same test pins the named install instruction instead.
//! `freecadcmd` (the CLI default converter, and the only B-rep edit tool)
//! has not been run on the Linux validation host. Which converter is the
//! supported default is still the user's decision (AGENTS.md C1); both
//! paths exist and neither is linked.

use std::io::Read;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::{CadError, CadUnits, ValidatedMesh, load_and_validate_mesh};

/// Bytes of a STEP file read to find the header and the schema identifier.
///
/// `FILE_SCHEMA` lives in the header, so the whole file never has to be
/// buffered; a 500 MB assembly STEP is read in constant memory.
pub const STEP_HEADER_PROBE_BYTES: u64 = 64 * 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepConverter {
    FreeCadCmd,
    Gmsh,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum BrepEditOp {
    Fillet { radius_m: f64 },
    Chamfer { distance_m: f64 },
    Shell { thickness_m: f64 },
    BooleanUnion { tool_step: String },
    BooleanCut { tool_step: String },
}

/// Renders `s` as a single-quoted Python string literal.
///
/// The generated FreeCAD scripts embed file paths. Interpolating a path
/// directly meant a file called `a'b.step` (or one containing a backslash
/// sequence) produced a broken or wrong script, so every path goes through
/// this escape.
fn py_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// Reads at most [`STEP_HEADER_PROBE_BYTES`] of a STEP file as text.
fn read_step_probe(step_path: &Path) -> Result<String, CadError> {
    let file = std::fs::File::open(step_path).map_err(|source| CadError::Io {
        path: step_path.display().to_string(),
        source,
    })?;
    let mut buf = Vec::new();
    file.take(STEP_HEADER_PROBE_BYTES)
        .read_to_end(&mut buf)
        .map_err(|source| CadError::Io {
            path: step_path.display().to_string(),
            source,
        })?;
    // STEP is ASCII; a lossy decode keeps the header readable even if the file
    // carries stray bytes, and the header check below still has the final say.
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Validates STEP header (`ISO-10303-21;`) and rejects proprietary CATIA files
/// with instructions to export STEP AP242.
///
/// Returns the schema token found in the header (`AP242`, `AP214`, `AP203`) or
/// `"STEP"` when the header names none of them.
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
    let raw = read_step_probe(step_path)?;
    if !raw.contains("ISO-10303-21;") {
        return Err(CadError::Parse {
            path: step_path.display().to_string(),
            message: format!(
                "missing ISO-10303-21 STEP header in the first {STEP_HEADER_PROBE_BYTES} bytes"
            ),
        });
    }
    let schema = classify_step_schema(&raw);
    Ok(schema.to_string())
}

/// Classifies a STEP header by its application-protocol identifier.
///
/// `FILE_SCHEMA` names the application protocol by its official identifier, not
/// by the short `APnnn` label: AP203 is `CONFIG_CONTROL_DESIGN`, AP214 is
/// `AUTOMOTIVE_DESIGN`. Matching only `AP203`/`AP214` used to classify every
/// real AP203 and AP214 file as `"STEP"`.
fn classify_step_schema(header: &str) -> &'static str {
    if header.contains("AP242")
        || header.contains("MANAGED_MODEL_BASED_3D_ENGINEERING")
    {
        "AP242"
    } else if header.contains("AUTOMOTIVE_DESIGN") || header.contains("AP214") {
        "AP214"
    } else if header.contains("CONFIG_CONTROL_DESIGN") || header.contains("AP203") {
        "AP203"
    } else {
        "STEP"
    }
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
            // `Shape.tessellate` returns a single (vertices, facets) tuple and
            // `Mesh.Mesh.addFacets` expects a list of such tuples, so the old
            // one-liner was not a valid FreeCAD call. `MeshPart.meshFromShape`
            // is the documented B-rep-to-mesh path.
            let py = format!(
                "import Part, Mesh, MeshPart\nshape = Part.read({})\nmesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.05, AngularDeflection=0.5, Relative=False)\nmesh.write({})\n",
                py_string_literal(&step_path.display().to_string()),
                py_string_literal(&out_stl.display().to_string())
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
                        "external 'freecadcmd' CLI unavailable ({e}); install FreeCAD and add to PATH \
                         (script kept at {})",
                        script_path.display()
                    ),
                })?;
            if !out.status.success() {
                return Err(CadError::Parse {
                    path: step_path.display().to_string(),
                    message: format!(
                        "freecadcmd STEP tessellation failed (script {}): {}",
                        script_path.display(),
                        String::from_utf8_lossy(&out.stderr)
                    ),
                });
            }
        }
    }
    // A zero-exit CLI is not a mesh: the loader checks the file exists,
    // is finite, watertight and positively oriented.
    load_and_validate_mesh(out_stl, units)
}


/// FreeCAD Python script exporting each part STL as one STEP solid:
/// every part is imported as a mesh, converted to a shape, named, and
/// all shapes written as one AP214 STEP compound. Paths are quoted
/// with `py_string_literal`.
pub fn build_step_export_script(part_stls: &[(String, String)], out_step: &Path) -> String {
    let mut s = String::new();
    s.push_str("import Part, Mesh\n");
    s.push_str("shapes = []\n");
    for (name, stl) in part_stls {
        s.push_str(&format!("__m = Mesh.Mesh({})\n", py_string_literal(stl)));
        s.push_str(&format!("__s = __m.toShape()\n__s.Label = {}\nshapes.append(__s)\n", py_string_literal(name)));
    }
    s.push_str("import Part as _P\n_comp = _P.Compound(shapes)\n_comp.exportStep(");
    s.push_str(&py_string_literal(&out_step.display().to_string()));
    s.push_str(")\n");
    s
}

/// Export STL parts to STEP via external `freecadcmd` (never linked).
/// Returns Err naming the missing external tool when freecadcmd is
/// absent; never writes a fake STEP file. On success the STEP-derived
/// mesh is reloaded and validated by the caller (see
/// `import_step_external`).
pub fn export_step_external(part_stls: &[(String, String)], out_step: &Path) -> Result<(), CadError> {
    if part_stls.is_empty() {
        return Err(CadError::Parse { path: out_step.display().to_string(), message: "STEP export refused: no parts to export".to_string() });
    }
    for (name, stl) in part_stls {
        if !Path::new(stl).exists() {
            return Err(CadError::Parse { path: stl.clone(), message: format!("STEP export refused: part '{name}' STL does not exist") });
        }
    }
    let script_path = out_step.with_extension("export.py");
    let py = build_step_export_script(part_stls, out_step);
    std::fs::write(&script_path, py).map_err(|source| CadError::Io { path: script_path.display().to_string(), source })?;
    let out = Command::new("freecadcmd").arg(&script_path).output()
        .map_err(|e| CadError::Parse { path: out_step.display().to_string(), message: format!("external 'freecadcmd' CLI unavailable ({e}); install FreeCAD and add to PATH (script kept at {})", script_path.display()) })?;
    if !out.status.success() {
        return Err(CadError::Parse { path: out_step.display().to_string(), message: format!("freecadcmd STEP export failed (script {}): {}", script_path.display(), String::from_utf8_lossy(&out.stderr)) });
    }
    if !out_step.exists() {
        return Err(CadError::Parse { path: out_step.display().to_string(), message: format!("freecadcmd exited 0 but wrote no STEP file (script {})", script_path.display()) });
    }
    let _ = validate_step_header(out_step)?;
    Ok(())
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
            // FreeCAD's makeThickness takes a negative value to offset the
            // wall inward (hollow the solid); a positive value offsets
            // outward. We want the inward shell.
            format!("res = shape.makeThickness([], -{t_mm}, 1e-3)")
        }
        BrepEditOp::BooleanUnion { tool_step } => {
            if tool_step.trim().is_empty() {
                return Err(CadError::InvalidBody(
                    "boolean union needs a non-empty tool_step path".into(),
                ));
            }
            validate_step_header(Path::new(tool_step))?;
            format!(
                "tool = Part.read({})\nres = shape.fuse(tool)",
                py_string_literal(tool_step)
            )
        }
        BrepEditOp::BooleanCut { tool_step } => {
            if tool_step.trim().is_empty() {
                return Err(CadError::InvalidBody(
                    "boolean cut needs a non-empty tool_step path".into(),
                ));
            }
            validate_step_header(Path::new(tool_step))?;
            format!(
                "tool = Part.read({})\nres = shape.cut(tool)",
                py_string_literal(tool_step)
            )
        }
    };
    Ok(format!(
        "import Part\nshape = Part.read({})\n{body}\nres.exportStep({})\n",
        py_string_literal(&in_step.display().to_string()),
        py_string_literal(&out_step.display().to_string())
    ))
}

/// C6: Executes a B-rep editing operation via external `freecadcmd` (Option A,
/// never linking a GPL/LGPL CAD kernel).
///
/// A zero exit status is not treated as success on its own: the output file
/// must exist, be non-empty, and carry a STEP header. FreeCAD can exit 0 after
/// printing a warning without writing anything.
pub fn edit_brep_external(
    in_step: &Path,
    out_step: &Path,
    op: &BrepEditOp,
) -> Result<(), CadError> {
    let _ = validate_step_header(in_step)?;
    if out_step == in_step {
        return Err(CadError::InvalidBody(
            "out_step must differ from in_step; the edit writes a new file".into(),
        ));
    }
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
                "external 'freecadcmd' CLI unavailable ({e}); install FreeCAD and add to PATH \
                 (script kept at {})",
                script_path.display()
            ),
        })?;
    if !out.status.success() {
        return Err(CadError::Parse {
            path: in_step.display().to_string(),
            message: format!(
                "freecadcmd B-rep edit failed (script {}): {}",
                script_path.display(),
                String::from_utf8_lossy(&out.stderr)
            ),
        });
    }
    // The artifact, not the exit code, decides whether the edit worked.
    match std::fs::metadata(out_step) {
        Ok(meta) if meta.len() > 0 => {}
        Ok(_) => {
            return Err(CadError::Parse {
                path: out_step.display().to_string(),
                message: format!(
                    "freecadcmd exited 0 but wrote an empty file (script {})",
                    script_path.display()
                ),
            });
        }
        Err(_) => {
            return Err(CadError::Parse {
                path: out_step.display().to_string(),
                message: format!(
                    "freecadcmd exited 0 but wrote no output file (script {})",
                    script_path.display()
                ),
            });
        }
    }
    validate_step_header(out_step)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("blackbird_step_test_{tag}"));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    fn write_minimal_step(path: &Path, schema: &str) {
        std::fs::write(
            path,
            format!(
                "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('x'),'2;1');\n\
                 FILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
            ),
        )
        .unwrap();
    }

    #[test]
    fn validates_step_header_and_rejects_catia() {
        let dir = scratch("header");
        let cat = dir.join("wing.CATPart");
        std::fs::write(&cat, "dummy").unwrap();
        let err = validate_step_header(&cat).unwrap_err();
        assert!(err.to_string().contains("AP242"));

        let stp = dir.join("box.step");
        std::fs::write(&stp, "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nEND-ISO-10303-21;\n").unwrap();
        assert_eq!(validate_step_header(&stp).unwrap(), "AP242");

        // A file without the ISO header is refused, not guessed at.
        let junk = dir.join("not_a_step.step");
        std::fs::write(&junk, "hello").unwrap();
        assert!(matches!(validate_step_header(&junk), Err(CadError::Parse { .. })));

        // A wrong extension is refused before any read.
        let txt = dir.join("notes.txt");
        std::fs::write(&txt, "ISO-10303-21;").unwrap();
        assert!(matches!(
            validate_step_header(&txt),
            Err(CadError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn step_schema_is_read_from_the_header_probe() {
        let dir = scratch("probe");
        for (name, schema, want) in [
            ("ap203.step", "CONFIG_CONTROL_DESIGN", "AP203"),
            ("ap214.stp", "AUTOMOTIVE_DESIGN", "AP214"),
            ("plain.stp", "SOMETHING_ELSE", "STEP"),
        ] {
            let p = dir.join(name);
            // Put each schema token into the header the way a real file does.
            let text = match want {
                "AP203" => "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\n".to_string(),
                "AP214" => "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n".to_string(),
                _ => format!("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('{schema}'));\n"),
            };
            std::fs::write(&p, text).unwrap();
            let got = validate_step_header(&p).unwrap();
            if want == "STEP" {
                assert_eq!(got, "STEP", "{name}");
            } else {
                assert_eq!(got, want, "{name}");
            }
        }
    }

    #[test]
    fn a_huge_step_file_is_read_without_buffering_it_all() {
        let dir = scratch("huge");
        let p = dir.join("big.step");
        // Header, then 3 MB of padding: bigger than the probe window.
        let mut text = String::from("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242'));\nDATA;\n");
        text.push_str(&"0.0,".repeat(800_000));
        std::fs::write(&p, text).unwrap();
        assert_eq!(validate_step_header(&p).unwrap(), "AP242");
        assert!(std::fs::metadata(&p).unwrap().len() > STEP_HEADER_PROBE_BYTES);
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

    #[test]
    fn shell_script_offsets_inward() {
        let s = build_brep_edit_script(
            Path::new("a.step"),
            Path::new("b.step"),
            &BrepEditOp::Shell { thickness_m: 0.002 },
        )
        .unwrap();
        // FreeCAD hollows inward for a negative thickness.
        assert!(s.contains("makeThickness([], -2"), "script: {s}");
        assert!(!s.contains("makeThickness([], 2"), "script: {s}");
    }

    #[test]
    fn a_quote_in_a_path_cannot_break_out_of_the_python_literal() {
        // Windows paths carry backslashes, and a filename may carry a quote.
        let nasty_in = Path::new(r"C:\work\a'b\wing.step");
        let nasty_out = Path::new(r"C:\work\a'b\wing_fillet.step");
        let s = build_brep_edit_script(nasty_in, nasty_out, &BrepEditOp::Fillet { radius_m: 0.01 })
            .unwrap();
        assert!(
            s.contains(r"Part.read('C:\\work\\a\'b\\wing.step')"),
            "script:\n{s}"
        );
        assert!(
            s.contains(r"exportStep('C:\\work\\a\'b\\wing_fillet.step')"),
            "script:\n{s}"
        );
        // No unescaped quote may end the literal early: every ' inside the
        // literal is preceded by a backslash.
        let literal = |line: &str| -> String {
            let start = line.find('\'').expect("opening quote");
            let rest = &line[start + 1..];
            let end = rest.find("')").expect("closing quote");
            rest[..end].to_string()
        };
        let read_line = s.lines().find(|l| l.contains("Part.read(")).unwrap();
        assert!(literal(read_line).contains("a\\'b"), "literal: {}", literal(read_line));
    }

    #[test]
    fn boolean_ops_require_a_readable_tool_step() {
        let missing = build_brep_edit_script(
            Path::new("a.step"),
            Path::new("b.step"),
            &BrepEditOp::BooleanCut { tool_step: String::new() },
        );
        assert!(matches!(missing, Err(CadError::InvalidBody(_))));

        let not_there = build_brep_edit_script(
            Path::new("a.step"),
            Path::new("b.step"),
            &BrepEditOp::BooleanCut {
                tool_step: "definitely/not/here.step".into(),
            },
        );
        assert!(matches!(not_there, Err(CadError::Io { .. })));

        let dir = scratch("boolean");
        let tool = dir.join("tool.step");
        write_minimal_step(&tool, "AP242");
        let ok = build_brep_edit_script(
            Path::new("a.step"),
            Path::new("b.step"),
            &BrepEditOp::BooleanUnion {
                tool_step: tool.display().to_string(),
            },
        )
        .unwrap();
        assert!(ok.contains("shape.fuse(tool)"), "script: {ok}");
    }

    #[test]
    fn editing_in_place_is_refused() {
        let dir = scratch("inplace");
        let p = dir.join("wing.step");
        write_minimal_step(&p, "AP242");
        let err = edit_brep_external(&p, &p, &BrepEditOp::Fillet { radius_m: 0.01 }).unwrap_err();
        assert!(matches!(err, CadError::InvalidBody(_)), "{err}");
    }
    #[test]
    fn the_checked_in_step_fixture_imports_through_gmsh_or_names_the_missing_tool() {
        // Fixture provenance: a 1x1x1 OpenCASCADE box written by
        // Gmsh 4.12.1 (`SetFactory("OpenCASCADE"); Box(1) =
        // {0,0,0, 1,1,1};` then `gmsh box.geo -0 -format step`).
        // AP214 header, coordinates 0..=1 in the file's units.
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/unit_box.step");
        assert_eq!(validate_step_header(&fixture).unwrap(), "AP214");

        let dir = scratch("fixture_import");
        let out_stl = dir.join("unit_box.stl");
        match import_step_external(&fixture, &out_stl, CadUnits::Meters, StepConverter::Gmsh) {
            Ok(validated) => {
                // Gmsh was present: the tessellation went through the
                // same mandatory validation as any mesh intake.
                assert!(validated.report.valid_for_solver, "{:?}", validated.report.errors);
                assert!(
                    (validated.report.volume_m3 - 1.0).abs() < 0.01,
                    "unit box volume: {}",
                    validated.report.volume_m3
                );
                assert!(validated.report.bbox_min_m.iter().all(|c| c.abs() < 0.01));
                assert!(validated.report.bbox_max_m.iter().all(|c| (c - 1.0).abs() < 0.01));
                assert!(out_stl.exists(), "converter output STL is kept");
            }
            Err(err) => {
                // No gmsh on PATH: the refusal must name the tool and
                // the fix, never a bare spawn error.
                let msg = err.to_string();
                assert!(msg.contains("gmsh"), "{msg}");
                assert!(msg.contains("install Gmsh"), "{msg}");
            }
        }
    }

    #[test]
    fn importing_a_missing_or_junk_step_is_refused_before_any_converter_runs() {
        let dir = scratch("refusals");
        let missing = dir.join("nope.step");
        let err = import_step_external(
            &missing,
            &dir.join("nope.stl"),
            CadUnits::Meters,
            StepConverter::Gmsh,
        )
        .unwrap_err();
        assert!(err.to_string().contains("nope.step"), "{err}");

        let junk = dir.join("junk.step");
        std::fs::write(&junk, "not a step file").unwrap();
        let err = import_step_external(
            &junk,
            &dir.join("junk.stl"),
            CadUnits::Meters,
            StepConverter::FreeCadCmd,
        )
        .unwrap_err();
        assert!(err.to_string().contains("ISO-10303-21"), "{err}");
        assert!(!dir.join("junk.stl").exists(), "no output for a refused input");
    }
}
