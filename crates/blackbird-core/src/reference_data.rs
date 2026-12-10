//! XFoil reference polar tables used as ground truth for validation.

use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct XfoilRefPoint {
    pub alpha_deg: f64,
    pub cl: f64,
    pub cd: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct XfoilRefTable {
    pub airfoil: String,
    pub reynolds: f64,
    pub points: Vec<XfoilRefPoint>,
}

/// Read and parse an XFoil reference table from `path`. On failure the
/// returned error string names the path.
pub fn load_xfoil_ref(path: &Path) -> Result<XfoilRefTable, String> {
    let contents = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    serde_json::from_str(&contents)
        .map_err(|e| format!("failed to parse {}: {}", path.display(), e))
}

/// The reference point at exactly `alpha_deg` (within 0.01 deg), else None.
/// No nearest-point fallback: the caller decides about that.
pub fn xfoil_point_at_alpha(
    table: &XfoilRefTable,
    alpha_deg: f64,
) -> Option<&XfoilRefPoint> {
    table
        .points
        .iter()
        .find(|point| (point.alpha_deg - alpha_deg).abs() <= 0.01)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn loads_naca0012_table() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases/naca0012_re1e6/xfoil_ref.json");
        let table = load_xfoil_ref(&path).expect("failed to load NACA 0012 XFoil reference table");
        assert_eq!(table.airfoil, "NACA 0012");
        assert_eq!(table.reynolds, 1_000_000.0);
        assert_eq!(table.points.len(), 5);
    }

    #[test]
    fn point_at_alpha_matches_and_misses() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases/naca0012_re1e6/xfoil_ref.json");
        let table = load_xfoil_ref(&path).expect("failed to load NACA 0012 XFoil reference table");

        let point = xfoil_point_at_alpha(&table, 4.0).expect("expected a point at 4.0 deg");
        assert!((point.cl - 0.45).abs() < 0.05);

        assert!(xfoil_point_at_alpha(&table, 4.005).is_some());
        assert!(xfoil_point_at_alpha(&table, 3.0).is_none());
        assert!(xfoil_point_at_alpha(&table, 99.0).is_none());
    }

    #[test]
    fn missing_file_error_names_path() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../cases/naca0012_re1e6/does_not_exist.json");
        let err = load_xfoil_ref(&path).expect_err("expected loading a missing file to fail");
        assert!(err.contains(&path.display().to_string()));
    }
}
