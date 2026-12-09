//! Saved run data for the UI (C5).
//!
//! A run file is the JSON the CLI prints for `run`: an object with
//! `receipt` and `results` keys, saved by the shell
//! (`blackbird run case.json > run.json`). This module reads that
//! file and shapes it for display. It holds no solver logic and
//! never runs a solve. Panels without usable data (no surface
//! pressure, another solver, no saved file) report that plainly
//! instead of inventing values.

use std::path::Path;

use blackbird_core::{RunReceipt};
use serde_json::Value;

/// One Cp point on the surface, for the contour view.
#[derive(Debug, Clone, PartialEq)]
pub struct CpPoint {
    pub x: f64,
    pub y: f64,
    pub cp: f64,
}

/// One streamline point, for the streamline view.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamPoint {
    pub x: f64,
    pub y: f64,
}

/// A saved run, ready to show: its receipt, its scene summary, and
/// the display data taken from its saved results.
#[derive(Debug, Clone)]
pub struct SavedRun {
    /// Source path as given, or a short label for built-in data.
    pub source: String,
    pub receipt: RunReceipt,
    /// `scene_hash` from the results, when present.
    pub scene_hash: Option<String>,
    /// `solver` from the results, when present.
    pub solver_name: Option<String>,
    /// Cp surface points (panel runs only).
    pub cp_surface: Vec<CpPoint>,
    /// Streamline points (panel runs only).
    pub streamlines: Vec<StreamPoint>,
    /// Polar samples `[[alpha_deg, cl], ...]` (panel runs only).
    pub polar: Vec<[f64; 2]>,
    /// Panel headline coefficients, when the results carry them.
    pub headline: Option<HeadlineView>,
    /// The full results JSON, kept for the raw view.
    pub results: Value,
}

/// Headline numbers shown in the case tree.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadlineView {
    pub cl: f64,
    pub cd: f64,
    pub cm: f64,
    pub attached_flow: bool,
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
    let value: Value = serde_json::from_str(raw)
        .map_err(|e| RunFileError::NotJson(e.to_string()))?;
    saved_run_from_value(path.display().to_string(), &value)
}

/// Shapes an already-parsed run object (`{"receipt": ..., "results": ...}`).
pub fn saved_run_from_value(source: String, value: &Value) -> Result<SavedRun, RunFileError> {
    let receipt_value = value
        .get("receipt")
        .ok_or(RunFileError::MissingReceipt)?;
    let receipt: RunReceipt = serde_json::from_value(receipt_value.clone())
        .map_err(|e| RunFileError::BadReceipt(e.to_string()))?;
    let results = value.get("results").cloned().unwrap_or(Value::Null);

    let scene_hash = results
        .get("scene_hash")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let solver_name = results
        .get("solver")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let panel = results.get("panel_2d");
    // `cp_surface` rows are [x, cp] pairs in the saved results.
    let cp_surface = panel_points(panel);
    // Saved panel results carry no streamline field; the 3D view
    // draws its own display streamlines. Keep this empty so the
    // saved-streamline view reports that plainly.
    let streamlines: Vec<StreamPoint> = Vec::new();
    let polar = polar_points(panel);
    let headline = panel.and_then(|p| {
        Some(HeadlineView {
            cl: p.get("cl")?.as_f64()?,
            cd: p.get("cd")?.as_f64()?,
            cm: p.get("cm_quarter_chord")?.as_f64()?,
            attached_flow: p.get("attached_flow")?.as_bool()?,
        })
    });

    Ok(SavedRun {
        source,
        receipt,
        scene_hash,
        solver_name,
        cp_surface,
        streamlines,
        polar,
        headline,
        results,
    })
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
        let (x, y, cp) = match a.len() {
            2 => {
                let (Some(x), Some(cp)) = (a[0].as_f64(), a[1].as_f64()) else {
                    continue;
                };
                (x, 0.0, cp)
            }
            n if n >= 3 => {
                let (Some(x), Some(y), Some(cp)) =
                    (a[0].as_f64(), a[1].as_f64(), a[2].as_f64())
                else {
                    continue;
                };
                (x, y, cp)
            }
            _ => continue,
        };
        if x.is_finite() && y.is_finite() && cp.is_finite() {
            out.push(CpPoint { x, y, cp });
        }
    }
    out
}

fn polar_points(panel: Option<&Value>) -> Vec<[f64; 2]> {
    // A saved panel result is one alpha point, so the polar view is
    // that single point. The UI never solves other alphas itself.
    let Some(p) = panel else { return Vec::new() };
    let (Some(alpha), Some(cl)) = (p.get("alpha_deg").and_then(|v| v.as_f64()), p.get("cl").and_then(|v| v.as_f64())) else {
        return Vec::new();
    };
    if alpha.is_finite() && cl.is_finite() {
        vec![[alpha, cl]]
    } else {
        Vec::new()
    }
}

/// One line of the case tree for a run. Kept pure so tests can check
/// the tree without a window.
pub fn case_tree_lines(run: &SavedRun) -> Vec<String> {
    let r = &run.receipt;
    let mut lines = vec![
        format!("Run {}", short_hash(&r.run_id)),
        format!("  Solver: {} (v{})", r.solver, r.solver_version),
        format!("  Status: {}", r.status),
        format!("  Seed: {}", r.seed),
        format!("  Host: {}", r.host_gpu),
        format!("  Scene hash: {}", short_hash(&r.scene_hash)),
        format!("  Results hash: {}", short_hash(&r.results_hash)),
    ];
    if let Some(name) = &run.solver_name {
        lines.push(format!("  Results solver: {name}"));
    }
    if let Some(h) = &run.headline {
        lines.push(format!("  Cl {:.4} | Cd {:.5} | Cm {:.4}", h.cl, h.cd, h.cm));
        lines.push(format!("  Attached flow: {}", h.attached_flow));
    } else {
        lines.push(format!(
            "  Cl {:.4} | Cd {:.5} | Cm {:.4}",
            r.headline_coefficients.cl, r.headline_coefficients.cd, r.headline_coefficients.cm
        ));
    }
    lines.push(format!("  Cp points: {}", run.cp_surface.len()));
    lines.push(format!("  Streamline points: {}", run.streamlines.len()));
    lines
}

fn short_hash(s: &str) -> String {
    if s.len() > 12 {
        s[..12].to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn saved_panel_run_shapes_views() {
        let run = saved_run_from_value("test".to_string(), &panel_run_json()).unwrap();
        assert_eq!(run.receipt.solver, "panel_2d");
        assert_eq!(run.receipt.run_id, "run-0123456789abcdef");
        assert_eq!(run.cp_surface.len(), 3);
        assert_eq!(run.cp_surface[0].cp, -1.2);
        assert!(run.streamlines.is_empty(), "saved panel results carry no streamline field");
        assert_eq!(run.polar, vec![[4.0, 0.5]]);
        let h = run.headline.as_ref().expect("headline");
        assert!((h.cl - 0.5).abs() < 1e-12);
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
        assert!(run.streamlines.is_empty());
        assert!(run.polar.is_empty());
        assert!(run.headline.is_none());
    }

    #[test]
    fn run_file_with_utf8_bom_loads() {
        use std::io::Write;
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
