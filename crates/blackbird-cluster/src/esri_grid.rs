//! ESRI ASCII grid (`.asc`) read/write — the terrain exchange format.
//!
//! Header lines are `key value` pairs, case-insensitive on the key:
//! `ncols`, `nrows`, `xllcorner`, `yllcorner`, `cellsize`, and
//! `nodata_value` (optional; the format's standard default is -9999).
//! Values follow row-major, first row the northernmost, one row of
//! whitespace-separated numbers per line on write.
//!
//! Refusals are by name, never clamped: a missing required header key, a
//! non-positive or non-finite `cellsize`, a non-positive dimension, a
//! non-finite corner, a value count that is not exactly `ncols * nrows`,
//! or a non-finite value that is not the stated `nodata_value` all refuse
//! with the offending field named. The default `nodata_value` of -9999 is
//! the format standard, stated here and in every written header — it is a
//! declared sentinel, not a silent floor on data.

use std::fmt::Write as _;

use crate::comm::ClusterError;

/// The format's standard no-data sentinel, used only when the header does
/// not state one. Written into every header this module produces so a
/// reader can see which sentinel a file carries.
pub const ESRI_DEFAULT_NODATA: f64 = -9999.0;

/// One ESRI ASCII grid in memory: dimensions, georeference, the stated
/// no-data sentinel, and the row-major values (first row northernmost).
#[derive(Debug, Clone, PartialEq)]
pub struct EsriGrid {
    pub ncols: usize,
    pub nrows: usize,
    pub xllcorner: f64,
    pub yllcorner: f64,
    pub cellsize: f64,
    pub nodata_value: f64,
    /// Row-major values, `values[row * ncols + col]`, first row the
    /// northernmost row of the grid.
    pub values: Vec<f64>,
}

fn bad(field: &'static str, reason: String) -> ClusterError {
    ClusterError::VtkParse(format!("ESRI grid refused {field}: {reason}"))
}

impl EsriGrid {
    /// Validate the in-memory grid before writing: dimensions, cellsize,
    /// corners and sentinel finite, values exactly `ncols * nrows`, every
    /// value finite or exactly the stated nodata sentinel.
    pub fn validate(&self) -> Result<(), ClusterError> {
        if self.ncols == 0 {
            return Err(bad("ncols", "must be positive, got 0".to_string()));
        }
        if self.nrows == 0 {
            return Err(bad("nrows", "must be positive, got 0".to_string()));
        }
        if !self.cellsize.is_finite() || self.cellsize <= 0.0 {
            return Err(bad(
                "cellsize",
                format!("must be finite and positive, got {}", self.cellsize),
            ));
        }
        for (field, v) in [("xllcorner", self.xllcorner), ("yllcorner", self.yllcorner)] {
            if !v.is_finite() {
                let _ = field;
                return Err(bad(
                    if field == "xllcorner" { "xllcorner" } else { "yllcorner" },
                    format!("must be finite, got {v}"),
                ));
            }
        }
        if !self.nodata_value.is_finite() {
            return Err(bad(
                "nodata_value",
                format!("must be finite, got {}", self.nodata_value),
            ));
        }
        let expected = self
            .ncols
            .checked_mul(self.nrows)
            .ok_or_else(|| bad("ncols*nrows", "dimension product overflows usize".to_string()))?;
        if self.values.len() != expected {
            return Err(ClusterError::LengthMismatch {
                field: "esri_values",
                expected,
                got: self.values.len(),
            });
        }
        for (i, v) in self.values.iter().enumerate() {
            if !v.is_finite() && *v != self.nodata_value {
                return Err(ClusterError::NonFiniteFieldSample(i));
            }
        }
        Ok(())
    }

    /// Write as ESRI ASCII grid text: the six header lines (always stating
    /// `nodata_value`, so the sentinel in the file is explicit), then one
    /// row of values per line.
    pub fn to_ascii(&self) -> Result<String, ClusterError> {
        self.validate()?;
        let mut out = String::new();
        let _ = writeln!(out, "ncols {}", self.ncols);
        let _ = writeln!(out, "nrows {}", self.nrows);
        let _ = writeln!(out, "xllcorner {:.10e}", self.xllcorner);
        let _ = writeln!(out, "yllcorner {:.10e}", self.yllcorner);
        let _ = writeln!(out, "cellsize {:.10e}", self.cellsize);
        let _ = writeln!(out, "nodata_value {:.10e}", self.nodata_value);
        for row in 0..self.nrows {
            for col in 0..self.ncols {
                if col > 0 {
                    let _ = write!(out, " ");
                }
                let _ = write!(out, "{:.10e}", self.values[row * self.ncols + col]);
            }
            let _ = writeln!(out);
        }
        Ok(out)
    }

    /// Extrema over the cells that carry data (not the nodata sentinel).
    /// `None` when every cell is nodata: there is no measured extremum to
    /// report, and inventing one from the sentinel would name -9999 as a
    /// height.
    pub fn data_extrema(&self) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut any = false;
        for v in &self.values {
            if *v == self.nodata_value || !v.is_finite() {
                continue;
            }
            any = true;
            if *v < lo {
                lo = *v;
            }
            if *v > hi {
                hi = *v;
            }
        }
        if any {
            Some((lo, hi))
        } else {
            None
        }
    }
}

/// Parse ESRI ASCII grid text. Header keys are case-insensitive; the six
/// known keys are consumed wherever they appear before the data block.
/// Unknown header lines are refused by name rather than skipped: a file
/// carrying a header this reader does not understand is not the file its
/// data claims to be.
pub fn parse_esri_grid(text: &str) -> Result<EsriGrid, ClusterError> {
    let mut ncols: Option<usize> = None;
    let mut nrows: Option<usize> = None;
    let mut xllcorner: Option<f64> = None;
    let mut yllcorner: Option<f64> = None;
    let mut cellsize: Option<f64> = None;
    let mut nodata_value: Option<f64> = None;
    let mut values: Vec<f64> = Vec::new();
    let mut in_data = false;

    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if !in_data {
            let mut parts = line.splitn(2, char::is_whitespace);
            let key = parts.next().unwrap_or("").to_ascii_lowercase();
            let rest = parts.next().map(str::trim);
            match key.as_str() {
                "ncols" | "nrows" | "xllcorner" | "yllcorner" | "cellsize" | "nodata_value" => {
                    let raw = rest.unwrap_or("");
                    if raw.is_empty() {
                        return Err(bad(
                            match key.as_str() {
                                "ncols" => "ncols",
                                "nrows" => "nrows",
                                "xllcorner" => "xllcorner",
                                "yllcorner" => "yllcorner",
                                "nodata_value" => "nodata_value",
                                _ => "cellsize",
                            },
                            format!("header on line {} carries no value", lineno + 1),
                        ));
                    }
                    match key.as_str() {
                        "ncols" | "nrows" => {
                            let v: usize = raw.parse().map_err(|_| {
                                bad(
                                    if key == "ncols" { "ncols" } else { "nrows" },
                                    format!(
                                        "value {raw:?} on line {} is not a whole number of cells",
                                        lineno + 1
                                    ),
                                )
                            })?;
                            if key == "ncols" {
                                if ncols.is_some() {
                                    return Err(bad("ncols", "stated twice".to_string()));
                                }
                                ncols = Some(v);
                            } else {
                                if nrows.is_some() {
                                    return Err(bad("nrows", "stated twice".to_string()));
                                }
                                nrows = Some(v);
                            }
                        }
                        _ => {
                            let v: f64 = raw.parse().map_err(|_| {
                                bad(
                                    match key.as_str() {
                                        "xllcorner" => "xllcorner",
                                        "yllcorner" => "yllcorner",
                                        "nodata_value" => "nodata_value",
                                        _ => "cellsize",
                                    },
                                    format!(
                                        "value {raw:?} on line {} is not a number",
                                        lineno + 1
                                    ),
                                )
                            })?;
                            match key.as_str() {
                                "xllcorner" => {
                                    if xllcorner.is_some() {
                                        return Err(bad("xllcorner", "stated twice".to_string()));
                                    }
                                    xllcorner = Some(v);
                                }
                                "yllcorner" => {
                                    if yllcorner.is_some() {
                                        return Err(bad("yllcorner", "stated twice".to_string()));
                                    }
                                    yllcorner = Some(v);
                                }
                                "cellsize" => {
                                    if cellsize.is_some() {
                                        return Err(bad("cellsize", "stated twice".to_string()));
                                    }
                                    cellsize = Some(v);
                                }
                                _ => {
                                    if nodata_value.is_some() {
                                        return Err(bad("nodata_value", "stated twice".to_string()));
                                    }
                                    nodata_value = Some(v);
                                }
                            }
                        }
                    }
                    continue;
                }
                _ => {
                    // The first line that is not a known header key starts
                    // the data block; every header key must precede it.
                    in_data = true;
                }
            }
        }
        for tok in line.split_whitespace() {
            let v: f64 = tok
                .parse()
                .map_err(|_| bad("values", format!("line {} token {tok:?} is not a number", lineno + 1)))?;
            values.push(v);
        }
    }

    let ncols = ncols.ok_or_else(|| bad("ncols", "required header key is missing".to_string()))?;
    let nrows = nrows.ok_or_else(|| bad("nrows", "required header key is missing".to_string()))?;
    let xllcorner =
        xllcorner.ok_or_else(|| bad("xllcorner", "required header key is missing".to_string()))?;
    let yllcorner =
        yllcorner.ok_or_else(|| bad("yllcorner", "required header key is missing".to_string()))?;
    let cellsize =
        cellsize.ok_or_else(|| bad("cellsize", "required header key is missing".to_string()))?;
    // An absent nodata_value takes the format-standard -9999, stated here
    // rather than assumed silently.
    let nodata_value = nodata_value.unwrap_or(ESRI_DEFAULT_NODATA);

    let grid = EsriGrid {
        ncols,
        nrows,
        xllcorner,
        yllcorner,
        cellsize,
        nodata_value,
        values,
    };
    grid.validate()?;
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_3x3() -> EsriGrid {
        EsriGrid {
            ncols: 3,
            nrows: 3,
            xllcorner: 500000.0,
            yllcorner: 4000000.0,
            cellsize: 30.0,
            nodata_value: ESRI_DEFAULT_NODATA,
            values: vec![1.0, 2.0, 3.0, 4.0, ESRI_DEFAULT_NODATA, 6.0, 7.0, 8.0, 9.0],
        }
    }

    #[test]
    fn grid_3x3_round_trips_header_values_and_nodata() {
        let src = grid_3x3();
        let text = src.to_ascii().expect("write 3x3 grid");
        // The written header states every key, including the sentinel.
        for key in ["ncols 3", "nrows 3", "cellsize", "nodata_value"] {
            assert!(text.contains(key), "header must state {key}:\n{text}");
        }
        let back = parse_esri_grid(&text).expect("parse written grid");
        assert_eq!(back.ncols, 3);
        assert_eq!(back.nrows, 3);
        assert!((back.xllcorner - 500000.0).abs() < 1e-6, "xllcorner {}", back.xllcorner);
        assert!((back.yllcorner - 4000000.0).abs() < 1e-6, "yllcorner {}", back.yllcorner);
        assert!((back.cellsize - 30.0).abs() < 1e-9, "cellsize {}", back.cellsize);
        assert_eq!(back.nodata_value, ESRI_DEFAULT_NODATA);
        assert_eq!(back.values.len(), 9, "row-major value count");
        for (a, b) in back.values.iter().zip(src.values.iter()) {
            assert!((a - b).abs() < 1e-9, "value {a} vs {b}");
        }
        // The nodata centre cell is excluded from the measured extrema.
        assert_eq!(back.data_extrema(), Some((1.0, 9.0)));
    }

    #[test]
    fn absent_nodata_header_takes_the_stated_standard_default() {
        let text = "ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2\n3 -9999\n";
        let grid = parse_esri_grid(text).expect("parse grid without nodata header");
        assert_eq!(grid.nodata_value, ESRI_DEFAULT_NODATA);
        assert_eq!(grid.data_extrema(), Some((1.0, 3.0)));
    }

    #[test]
    fn bad_grids_are_refused_by_name() {
        // Non-positive cellsize.
        let err = parse_esri_grid(
            "ncols 1\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 0\n5\n",
        )
        .expect_err("zero cellsize must refuse");
        assert!(err.to_string().contains("cellsize"), "{err}");
        // Missing required header key.
        let err = parse_esri_grid("nrows 1\nxllcorner 0\nyllcorner 0\ncellsize 1\n5\n")
            .expect_err("missing ncols must refuse");
        assert!(err.to_string().contains("ncols"), "{err}");
        // Value count that does not match the stated dimensions.
        let err = parse_esri_grid(
            "ncols 3\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2 3\n4 5\n",
        )
        .expect_err("short data block must refuse");
        assert!(err.to_string().contains("esri_values"), "{err}");
        // Writing a malformed grid refuses too.
        let mut bad_grid = grid_3x3();
        bad_grid.cellsize = -1.0;
        let err = bad_grid.to_ascii().expect_err("negative cellsize must refuse on write");
        assert!(err.to_string().contains("cellsize"), "{err}");
    }
}
