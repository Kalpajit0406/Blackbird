//! Saved run data for the UI (C5).
//!
//! A run file is the JSON the CLI prints for `run`: an object with
//! `receipt` and `results` keys, saved by the shell
//! (`blackbird run case.json > run.json`). This module reads that
//! file and shapes it for display. It holds no solver logic and
//! never runs a solve. Only panel runs carry surface pressure
//! data; other runs report that plainly instead of inventing values.
//!
//! A run file holds no case name and no operating point. The case
//! behind a run is found again by the receipt scene hash, which is
//! the SHA-256 of the case file (`CaseScene::canonical_hash`).

use std::path::{Path, PathBuf};

use blackbird_core::{Airfoil, CaseScene, RunReceipt};
use serde_json::Value;

/// One Cp point on the surface, for the contour view.
#[derive(Debug, Clone, PartialEq)]
pub struct CpPoint {
    pub x: f64,
    pub cp: f64,
}

/// A saved run, ready to show: its receipt and the display data
/// taken from its saved results.
#[derive(Debug, Clone)]
pub struct SavedRun {
    /// Source path as given, or a short label for built-in data.
    pub source: String,
    pub receipt: RunReceipt,
    /// Cp surface points (panel runs only).
    pub cp_surface: Vec<CpPoint>,
    /// Saved angle of attack in degrees (panel runs only).
    pub alpha_deg: Option<f64>,
}

/// A case whose hash matches a run receipt, plus the folder that
/// holds it. The folder resolves relative airfoil data paths.
#[derive(Debug, Clone)]
pub struct MatchedScene {
    pub scene: CaseScene,
    pub base_dir: PathBuf,
}

#[derive(Debug)]
pub enum RunFileError {
    Read(std::io::Error),
    NotJson(String),
    MissingReceipt,
    BadReceipt(String),
}

impl std::fmt::Display for RunFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read(e) => write!(f, "could not read run file: {e}"),
            Self::NotJson(m) => write!(f, "run file is not JSON: {m}"),
            Self::MissingReceipt => {
                write!(f, "run file has no `receipt` object; save the output of `blackbird run`")
            }
            Self::BadReceipt(m) => write!(f, "run file receipt is not valid: {m}"),
        }
    }
}

impl std::error::Error for RunFileError {}

/// Reads a saved run file (CLI `run` output) and shapes it for
/// display. Any solver is accepted; only panel runs carry surface
/// data, and the views say so when they do not.
pub fn load_run_file(path: &Path) -> Result<SavedRun, RunFileError> {
    let raw = std::fs::read_to_string(path).map_err(RunFileError::Read)?;
    // Shells on Windows (PowerShell Out-File) write a UTF-8 BOM.
    // serde_json rejects it, so drop one leading BOM before parsing.
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let value: Value =
        serde_json::from_str(raw).map_err(|e| RunFileError::NotJson(e.to_string()))?;
    saved_run_from_value(path.display().to_string(), &value)
}

/// Shapes an already-parsed run object (`{"receipt": ..., "results": ...}`).
pub fn saved_run_from_value(source: String, value: &Value) -> Result<SavedRun, RunFileError> {
    let receipt_value = value.get("receipt").ok_or(RunFileError::MissingReceipt)?;
    let receipt: RunReceipt = serde_json::from_value(receipt_value.clone())
        .map_err(|e| RunFileError::BadReceipt(e.to_string()))?;
    let results = value.get("results").cloned().unwrap_or(Value::Null);
    let panel = results.get("panel_2d");
    let cp_surface = panel_points(panel);
    let alpha_deg = panel
        .and_then(|p| p.get("alpha_deg"))
        .and_then(|v| v.as_f64())
        .filter(|a| a.is_finite());
    Ok(SavedRun { source, receipt, cp_surface, alpha_deg })
}

/// Reads `cp_surface` rows. Each row is `[x, cp]` in the saved
/// results (three-element rows `[x, y, cp]` are also accepted).
fn panel_points(panel: Option<&Value>) -> Vec<CpPoint> {
    let Some(arr) = panel
        .and_then(|p| p.get("cp_surface"))
        .and_then(|v| v.as_array())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(a) = item.as_array() else { continue };
        let (x, cp) = match a.len() {
            2 => {
                let (Some(x), Some(cp)) = (a[0].as_f64(), a[1].as_f64()) else { continue };
                (x, cp)
            }
            n if n >= 3 => {
                let (Some(x), Some(cp)) = (a[0].as_f64(), a[2].as_f64()) else { continue };
                (x, cp)
            }
            _ => continue,
        };
        if x.is_finite() && cp.is_finite() {
            out.push(CpPoint { x, cp });
        }
    }
    out
}

/// Finds the case whose canonical hash equals `scene_hash`.
///
/// Candidates, in order: the `--scene` file when given, the bundled
/// first-flight template, and every `scene.json` under a `cases`
/// folder below the current folder (or its parent, which is the
/// workspace root when tests run inside a crate). This is a lookup
/// only: it parses case files and never runs a solver.
pub fn find_scene_by_hash(scene_hash: &str, extra_scene: Option<&Path>) -> Option<MatchedScene> {
    let mut candidates: Vec<(CaseScene, PathBuf)> = Vec::new();

    if let Some(path) = extra_scene {
        if let Some(m) = parse_scene_file(path) {
            candidates.push(m);
        }
    }
    if let Ok(scene) = CaseScene::first_flight_naca0012_scene() {
        candidates.push((scene, PathBuf::from(".")));
    }
    for root in search_roots() {
        let cases = root.join("cases");
        if cases.is_dir() {
            let mut files = Vec::new();
            collect_scene_files(&cases, &mut files);
            for f in files {
                if let Some(m) = parse_scene_file(&f) {
                    candidates.push(m);
                }
            }
        }
    }

    candidates.into_iter().find(|(scene, _)| {
        scene.canonical_hash().map(|h| h == scene_hash).unwrap_or(false)
    }).map(|(scene, base_dir)| MatchedScene { scene, base_dir })
}

fn search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            roots.push(parent.to_path_buf());
        }
    }
    roots
}

fn collect_scene_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_scene_files(&path, out);
        } else if path.file_name().is_some_and(|n| n == "scene.json") {
            out.push(path);
        }
    }
}

fn parse_scene_file(path: &Path) -> Option<(CaseScene, PathBuf)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let scene = CaseScene::from_json_str(&raw).ok()?;
    let base_dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
    Some((scene, base_dir))
}

/// Loads the airfoil geometry for a matched scene. This reads
/// geometry only; it never solves. Relative data paths resolve
/// against `base_dir` (the folder that holds the case file).
pub fn resolve_airfoil(scene: &CaseScene, base_dir: &Path) -> Result<Airfoil, String> {
    use blackbird_core::scene::AirfoilSource;
    match &scene.airfoil {
        None => Err("this case has no airfoil".to_string()),
        Some(AirfoilSource::Naca4 { code }) => {
            Airfoil::naca4(code, 65).map_err(|e| e.to_string())
        }
        Some(AirfoilSource::UiucDat { path }) => {
            let full = if Path::new(path).is_absolute() {
                Path::new(path).to_path_buf()
            } else {
                base_dir.join(path)
            };
            let raw = std::fs::read_to_string(&full)
                .map_err(|e| format!("could not read {}: {e}", full.display()))?;
            Airfoil::from_uiuc_dat(&raw).map_err(|e| e.to_string())
        }
    }
}

/// One line of the case tree for a run. Kept pure so tests can check
/// the tree without a window.
pub fn case_tree_lines(run: &SavedRun) -> Vec<String> {
    let r = &run.receipt;
    let h = &r.headline_coefficients;
    vec![
        format!("Run {}", short_hash(&r.run_id)),
        format!("  Solver: {} (v{})", r.solver, r.solver_version),
        format!("  Status: {}", r.status),
        format!("  Seed: {}", r.seed),
        format!("  Host: {}", r.host_gpu),
        format!("  Scene hash: {}", short_hash(&r.scene_hash)),
        format!("  Results hash: {}", short_hash(&r.results_hash)),
        format!("  Cl {:.4} | Cd {:.5} | Cm {:.4}", h.cl, h.cd, h.cm),
        format!("  Attached flow: {}", h.attached_flow),
        format!("  Cp points: {}", run.cp_surface.len()),
    ]
}

/// Lines for the scene panel of an open run.
///
/// With a matched case: its name, solver, operating point, airfoil,
/// and seed. Without one: what the run file itself proves (receipt
/// hash, saved alpha when present) plus the plain not-found line.
/// Demo values never appear here as run values.
pub fn scene_lines(run: &SavedRun, matched: Option<&CaseScene>) -> Vec<String> {
    match matched {
        Some(scene) => {
            use blackbird_core::scene::AirfoilSource;
            let op = &scene.operating_point;
            let airfoil = match &scene.airfoil {
                Some(AirfoilSource::Naca4 { code }) => format!("NACA {code}"),
                Some(AirfoilSource::UiucDat { path }) => path.clone(),
                None => "no airfoil".to_string(),
            };
            vec![
                format!("  {} (solver {})", scene.case_name, scene.solver.name()),
                format!(
                    "  Alpha {:.2} deg | Re {:.2} | Mach {:.2} | n_crit {:.1}",
                    op.angle_of_attack_deg, op.reynolds_number, op.mach, op.n_crit
                ),
                format!("  Airfoil: {airfoil}"),
                format!("  Seed: {}", scene.seed),
            ]
        }
        None => {
            let mut lines = vec![
                format!("  Case hash: {}", short_hash(&run.receipt.scene_hash)),
                "  Case file not found for this run.".to_string(),
            ];
            if let Some(alpha) = run.alpha_deg {
                lines.push(format!("  Alpha {alpha:.2} deg (saved in run)"));
            }
            lines
        }
    }
}

fn short_hash(s: &str) -> String {
    // Character-based, not byte-based: a receipt field with a multi-byte
    // character must not panic on a slice boundary.
    const SHOWN: usize = 12;
    if s.chars().count() > SHOWN {
        s.chars().take(SHOWN).collect()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn panel_run_json() -> Value {
        serde_json::json!({
            "receipt": {
                "run_id": "run-0123456789abcdef",
                "scene_hash": "aaaa1111222233334444555566667777888899990000",
                "solver": "panel_2d",
                "solver_version": "0.1.0",
                "seed": 7,
                "host_gpu": "test-host",
                "status": "completed",
                "results_hash": "bbbb1111222233334444555566667777888899990000",
                "headline_coefficients": {"cl": 0.5, "cd": 0.01, "cm": -0.02, "attached_flow": true}
            },
            "results": {
                "scene_hash": "aaaa1111222233334444555566667777888899990000",
                "solver": "panel_2d",
                "atmosphere": {},
                "panel_2d": {
                    "alpha_deg": 4.0,
                    "cl": 0.5, "cd": 0.01, "cm_quarter_chord": -0.02, "attached_flow": true,
                    "cp_surface": [[1.0, -1.2], [0.5, -0.4], [0.0, 0.1]]
                }
            }
        })
    }

    fn template_hash() -> String {
        CaseScene::first_flight_naca0012_scene().unwrap().canonical_hash().unwrap()
    }

    #[test]
    fn saved_panel_run_shapes_views() {
        let run = saved_run_from_value("test".to_string(), &panel_run_json()).unwrap();
        assert_eq!(run.receipt.solver, "panel_2d");
        assert_eq!(run.receipt.run_id, "run-0123456789abcdef");
        assert_eq!(run.cp_surface.len(), 3);
        assert_eq!(run.cp_surface[0].cp, -1.2);
        assert_eq!(run.alpha_deg, Some(4.0));
        let lines = case_tree_lines(&run);
        assert!(lines.iter().any(|l| l.contains("0.5")));
        assert!(lines.iter().any(|l| l.contains("Cp points: 3")));
    }

    #[test]
    fn saved_non_panel_run_has_no_surface_data() {
        let value = serde_json::json!({
            "receipt": {
                "run_id": "r1", "scene_hash": "s", "solver": "vlm", "solver_version": "0.1.0",
                "seed": 0, "host_gpu": "h", "status": "completed", "results_hash": "x",
                "headline_coefficients": {"cl": 0.3, "cd": 0.02, "cm": 0.0, "attached_flow": true}
            },
            "results": {"scene_hash": "s", "solver": "vlm", "vlm": {"cl": 0.3}}
        });
        let run = saved_run_from_value("test".to_string(), &value).unwrap();
        assert!(run.cp_surface.is_empty());
        assert_eq!(run.alpha_deg, None);
        let lines = case_tree_lines(&run);
        assert!(lines.iter().any(|l| l.contains("Cp points: 0")));
    }

    #[test]
    fn matched_template_scene_lines_show_run_case() {
        let mut value = panel_run_json();
        let hash = template_hash();
        value["receipt"]["scene_hash"] = Value::String(hash.clone());
        value["results"]["scene_hash"] = Value::String(hash);
        let run = saved_run_from_value("test".to_string(), &value).unwrap();
        let matched = find_scene_by_hash(&run.receipt.scene_hash, None)
            .expect("bundled template must be found by hash");
        assert_eq!(matched.scene.case_name, "first_flight_naca0012");
        let lines = scene_lines(&run, Some(&matched.scene));
        assert!(lines.iter().any(|l| l.contains("first_flight_naca0012")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Alpha 4.00 deg")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Re 1000000.00")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("NACA 0012")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("not found")), "{lines:?}");
    }

    #[test]
    fn unknown_hash_lines_never_show_demo_values() {
        let run = saved_run_from_value("test".to_string(), &panel_run_json()).unwrap();
        assert!(find_scene_by_hash(&run.receipt.scene_hash, None).is_none());
        let lines = scene_lines(&run, None);
        assert!(lines.iter().any(|l| l.contains("Case file not found for this run.")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Alpha 4.00 deg (saved in run)")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("first_flight")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("1000000")), "{lines:?}");
    }

    #[test]
    fn run_file_with_utf8_bom_loads() {
        let path = std::env::temp_dir().join("blackbird_bom_run.json");
        let mut bytes = vec![0xefu8, 0xbb, 0xbf];
        bytes.extend_from_slice(panel_run_json().to_string().as_bytes());
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();
        drop(f);
        let run = load_run_file(&path).unwrap();
        assert_eq!(run.receipt.solver, "panel_2d");
        assert_eq!(run.cp_surface.len(), 3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn run_file_without_receipt_fails() {
        let value = serde_json::json!({"results": {}});
        assert!(matches!(
            saved_run_from_value("t".to_string(), &value),
            Err(RunFileError::MissingReceipt)
        ));
    }
}
