//! Airfoil geometry representation:
//! - NACA 4-digit analytical generator
//! - UIUC .dat parser (Selig and Lednicer formats)
//! - Kulfan CST (Class/Shape Transformation) canonical representation

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AirfoilError {
    #[error("invalid NACA 4-digit code '{0}' (expected 4 ASCII digits, e.g. '0012' or '2412')")]
    InvalidNacaCode(String),
    #[error("failed to parse UIUC .dat airfoil: {0}")]
    InvalidDatFormat(String),
    #[error("CST fitting failed: {0}")]
    CstFitFailed(String),
}

/// Canonical 2D airfoil section ordered in Selig convention (upper TE -> LE -> lower TE).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Airfoil {
    pub name: String,
    /// Normalized `(x/c, z/c)` coordinates, TE-upper -> LE -> TE-lower.
    pub points: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cst: Option<CstAirfoil>,
}

/// Kulfan CST parameterization (`N1 = 0.5`, `N2 = 1.0`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CstAirfoil {
    pub upper_weights: Vec<f64>,
    pub lower_weights: Vec<f64>,
    pub dz_te: f64,
}

fn binomial(n: usize, k: usize) -> f64 {
    let mut res = 1.0_f64;
    for i in 0..k {
        res *= (n - i) as f64 / (i + 1) as f64;
    }
    res
}

fn bernstein(n: usize, i: usize, x: f64) -> f64 {
    binomial(n, i) * x.powi(i as i32) * (1.0 - x).powi((n - i) as i32)
}

fn class_function(x: f64) -> f64 {
    if x <= 0.0 || x >= 1.0 {
        0.0
    } else {
        x.sqrt() * (1.0 - x)
    }
}

impl CstAirfoil {
    /// Evaluates upper and lower surface z/c at chordwise station `x` in `[0, 1]`.
    pub fn evaluate_surfaces(&self, x: f64) -> (f64, f64) {
        let c = class_function(x);
        let n_u = self.upper_weights.len().saturating_sub(1);
        let s_u: f64 = self
            .upper_weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * bernstein(n_u, i, x))
            .sum();

        let n_l = self.lower_weights.len().saturating_sub(1);
        let s_l: f64 = self
            .lower_weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * bernstein(n_l, i, x))
            .sum();

        let z_u = c * s_u + 0.5 * x * self.dz_te;
        let z_l = c * s_l - 0.5 * x * self.dz_te;
        (z_u, z_l)
    }

    /// Samples the CST airfoil in Selig order (upper TE -> LE -> lower TE).
    pub fn to_coordinates(&self, points_per_side: usize) -> Vec<[f64; 2]> {
        let n = points_per_side.max(16);
        let mut pts = Vec::with_capacity(2 * n - 1);
        // Upper surface: TE (1.0) -> LE (0.0)
        for i in 0..n {
            let beta = std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
            let x = 0.5 * (1.0 + beta.cos());
            let (z_u, _) = self.evaluate_surfaces(x);
            pts.push([x, z_u]);
        }
        // Lower surface: LE (skip 0.0) -> TE (1.0)
        for i in 1..n {
            let beta = std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
            let x = 0.5 * (1.0 - beta.cos());
            let (_, z_l) = self.evaluate_surfaces(x);
            pts.push([x, z_l]);
        }
        pts
    }

    /// Fits a CST representation of Bernstein order `order` to upper/lower points.
    pub fn fit_from_points(points: &[[f64; 2]], order: usize) -> Result<Self, AirfoilError> {
        if points.len() < 10 {
            return Err(AirfoilError::CstFitFailed("too few points".into()));
        }
        let le_idx = points
            .iter()
            .enumerate()
            .min_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .map(|(i, _)| i)
            .ok_or_else(|| AirfoilError::CstFitFailed("empty points".into()))?;

        let upper = &points[..=le_idx];
        let lower = &points[le_idx..];
        let dz_te = (upper.first().map(|p| p[1]).unwrap_or(0.0)
            - lower.last().map(|p| p[1]).unwrap_or(0.0))
        .abs();

        let fit_surface = |surf: &[[f64; 2]], sign: f64| -> Result<Vec<f64>, AirfoilError> {
            let interior: Vec<[f64; 2]> = surf
                .iter()
                .copied()
                .filter(|p| p[0] > 1e-4 && p[0] < 1.0 - 1e-4)
                .collect();
            let m = interior.len();
            let k = order + 1;
            if m < k {
                return Err(AirfoilError::CstFitFailed(
                    "insufficient interior points for CST order".into(),
                ));
            }
            let mut a = DMatrix::<f64>::zeros(m, k);
            let mut b = DVector::<f64>::zeros(m);
            for (row, p) in interior.iter().enumerate() {
                let x = p[0];
                let c = class_function(x);
                b[row] = p[1] - 0.5 * sign * x * dz_te;
                for col in 0..k {
                    a[(row, col)] = c * bernstein(order, col, x);
                }
            }
            let ata = a.transpose() * &a;
            let atb = a.transpose() * b;
            let sol = ata
                .lu()
                .solve(&atb)
                .ok_or_else(|| AirfoilError::CstFitFailed("singular normal equations".into()))?;
            Ok(sol.iter().copied().collect())
        };

        let upper_weights = fit_surface(upper, 1.0)?;
        let lower_weights = fit_surface(lower, -1.0)?;
        Ok(Self {
            upper_weights,
            lower_weights,
            dz_te,
        })
    }
}

impl Airfoil {
    /// Generates a NACA 4-digit airfoil with cosine clustering and sharp trailing edge.
    pub fn naca4(code: &str, points_per_side: usize) -> Result<Self, AirfoilError> {
        let trimmed = code.trim();
        let digits: Vec<u32> = trimmed
            .chars()
            .map(|c| c.to_digit(10))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| AirfoilError::InvalidNacaCode(code.to_string()))?;
        if digits.len() != 4 {
            return Err(AirfoilError::InvalidNacaCode(code.to_string()));
        }

        let m = digits[0] as f64 / 100.0;
        let p = digits[1] as f64 / 10.0;
        let t = (digits[2] * 10 + digits[3]) as f64 / 100.0;
        let n = points_per_side.max(20);

        let thickness = |x: f64| -> f64 {
            5.0 * t
                * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x.powi(2) + 0.2843 * x.powi(3)
                    - 0.1036 * x.powi(4))
        };
        let camber = |x: f64| -> (f64, f64) {
            if m == 0.0 || p == 0.0 {
                (0.0, 0.0)
            } else if x < p {
                let yc = (m / (p * p)) * (2.0 * p * x - x * x);
                let dyc = (2.0 * m / (p * p)) * (p - x);
                (yc, dyc)
            } else {
                let yc = (m / ((1.0 - p) * (1.0 - p))) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x);
                let dyc = (2.0 * m / ((1.0 - p) * (1.0 - p))) * (p - x);
                (yc, dyc)
            }
        };

        let mut upper = Vec::with_capacity(n);
        let mut lower = Vec::with_capacity(n);

        for i in 0..n {
            let beta = std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
            let x = 0.5 * (1.0 - beta.cos());
            let yt = thickness(x);
            let (yc, dyc) = camber(x);
            let theta = dyc.atan();
            upper.push([x - yt * theta.sin(), yc + yt * theta.cos()]);
            lower.push([x + yt * theta.sin(), yc - yt * theta.cos()]);
        }

        let mut points = Vec::with_capacity(2 * n - 1);
        for pt in upper.iter().rev() {
            points.push(*pt);
        }
        for pt in lower.iter().skip(1) {
            points.push(*pt);
        }

        let cst = CstAirfoil::fit_from_points(&points, 6).ok();
        Ok(Self {
            name: format!("NACA {trimmed}"),
            points,
            cst,
        })
    }

    /// Parses a UIUC `.dat` airfoil file in either Selig or Lednicer format.
    pub fn from_uiuc_dat(content: &str) -> Result<Self, AirfoilError> {
        let mut lines = content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty());
        let name = lines
            .next()
            .ok_or_else(|| AirfoilError::InvalidDatFormat("empty file".into()))?
            .to_string();

        let mut coords = Vec::<[f64; 2]>::new();
        for line in lines {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 2 {
                continue;
            }
            if let (Ok(x), Ok(y)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                coords.push([x, y]);
            }
        }
        if coords.len() < 6 {
            return Err(AirfoilError::InvalidDatFormat(
                "fewer than 6 coordinate pairs".into(),
            ));
        }

        // Lednicer files begin with a point-count header line where both values > 2.0.
        let points = if coords[0][0] > 2.0 && coords[0][1] > 2.0 {
            let n_up = coords[0][0].round() as usize;
            let n_lo = coords[0][1].round() as usize;
            let body = &coords[1..];
            if body.len() < n_up + n_lo {
                return Err(AirfoilError::InvalidDatFormat(
                    "Lednicer point count exceeds file length".into(),
                ));
            }
            let mut out = Vec::with_capacity(n_up + n_lo);
            for pt in body[..n_up].iter().rev() {
                out.push(*pt);
            }
            for pt in body[n_up..n_up + n_lo].iter().skip(1) {
                out.push(*pt);
            }
            out
        } else {
            coords
        };

        let cst = CstAirfoil::fit_from_points(&points, 6).ok();
        Ok(Self { name, points, cst })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn naca0012_is_symmetric_and_cst_fits() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        assert_eq!(foil.points.len(), 129);
        let max_z = foil.points.iter().map(|p| p[1]).fold(0.0_f64, f64::max);
        let min_z = foil.points.iter().map(|p| p[1]).fold(0.0_f64, f64::min);
        assert!((max_z + min_z).abs() < 1e-10);
        assert!((max_z - 0.06).abs() < 1e-3);
        let cst = foil.cst.as_ref().unwrap();
        let (zu, zl) = cst.evaluate_surfaces(0.3);
        assert!((zu + zl).abs() < 1e-6);
    }

    #[test]
    fn uiuc_selig_and_lednicer_parse() {
        let selig = "Test Selig\n1.0 0.0\n0.5 0.05\n0.0 0.0\n0.5 -0.05\n1.0 0.0\n0.8 -0.02\n";
        let a = Airfoil::from_uiuc_dat(selig).unwrap();
        assert_eq!(a.name, "Test Selig");
        assert_eq!(a.points.len(), 6);

        let lednicer = "Test Lednicer\n3. 3.\n0.0 0.0\n0.5 0.05\n1.0 0.0\n0.0 0.0\n0.5 -0.05\n1.0 0.0\n";
        let b = Airfoil::from_uiuc_dat(lednicer).unwrap();
        assert_eq!(b.points.len(), 5);
        assert!((b.points[0][0] - 1.0).abs() < 1e-9);
    }
}
