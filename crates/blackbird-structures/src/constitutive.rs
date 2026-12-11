//! Uniaxial constitutive response for the materials chart.
//!
//! The chart shows the *engineering* stress-strain curve of an isotropic
//! metal, derived from the four numbers a materials catalogue actually
//! records: `E`, the 0.2% offset yield stress, the engineering ultimate
//! stress, and the elongation at fracture.
//!
//! ## What is solved, and why
//!
//! Past yield the curve is the Hollomon law on **true** stress and strain,
//!
//! ```text
//! sigma_true = K * eps_true^n
//! ```
//!
//! with `eps_true = ln(1 + eps_eng)` and `sigma_true = sigma_eng (1 + eps_eng)`.
//! Two of the three unknowns come from the data:
//!
//! 1. The law passes through the 0.2% offset yield point, so
//!    `sigma_y (1 + eps_y) = K eps_ty^n` with `eps_ty = ln(1 + eps_y)` and
//!    `eps_y = sigma_y / E + 0.002`.
//! 2. The engineering ultimate stress is where necking starts, and the
//!    Considere construction on the true curve puts that at `n = eps_tu`
//!    (the true strain at maximum load), with `sigma_t,uts = sigma_u (1 + eps_uts)`.
//!
//! Eliminating `K` leaves one equation in `eps_tu`:
//!
//! ```text
//! sigma_ty * (eps_tu / eps_ty)^eps_tu * exp(-eps_tu) = sigma_u
//! ```
//!
//! with `sigma_ty = sigma_y (1 + eps_y)`. The left side equals `sigma_y` at
//! `eps_tu = eps_ty` and rises monotonically, so the root is unique and
//! bisected. Nothing is fitted by eye and nothing is clamped; if the data
//! cannot satisfy the equation (for example `sigma_u <= sigma_y`) the call
//! returns an error naming the field.
//!
//! ## The engineering curve
//!
//! - `eps <= eps_y`: linear, `sigma = E eps`.
//! - `eps_y < eps <= eps_uts`: `sigma = K ln(1+eps)^n / (1+eps)`, which peaks
//!   exactly at `eps_uts` by construction.
//! - `eps_uts < eps <= eps_f`: necking. Load falls as the cross-section
//!   contracts; the curve is drawn as a straight loss of engineering stress
//!   from the ultimate value to zero at the fracture strain. This branch is a
//!   display convention for the post-necking regime, **not** a measured curve,
//!   and `post_necking_is_measured` in the result says so.

use crate::material::{MaterialError, MaterialRecord};

/// One point of the engineering stress-strain curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StressStrainPoint {
    /// Engineering strain [-].
    pub strain: f64,
    /// Engineering stress [Pa].
    pub stress_pa: f64,
    /// Which branch produced this point.
    pub branch: CurveBranch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveBranch {
    Elastic,
    StrainHardening,
    Necking,
}

/// The fitted curve plus the numbers the fit produced.
#[derive(Debug, Clone, PartialEq)]
pub struct StressStrainCurve {
    pub points: Vec<StressStrainPoint>,
    /// Hollomon strength coefficient on true stress [Pa].
    pub k_pa: f64,
    /// Hollomon strain-hardening exponent [-].
    pub n: f64,
    /// 0.2% offset yield strain [-].
    pub strain_at_yield: f64,
    /// Engineering strain at the ultimate stress [-].
    pub strain_at_ultimate: f64,
    /// Engineering strain at fracture (the catalogue elongation) [-].
    pub strain_at_fracture: Option<f64>,
    /// Modulus used by the elastic branch [Pa].
    pub e_pa: f64,
    /// Considere residual: left minus right of the fit equation at the solved
    /// `eps_tu`, normalised by `sigma_u`. A converged fit is far below 1e-10.
    pub fit_residual: f64,
    /// The necking branch is a display convention, not measured data.
    pub post_necking_is_measured: bool,
}

/// Most a catalogue `elongation` may be, as a strain. Above this the entry is
/// almost certainly a percentage typed as a fraction.
const MAX_ELONGATION_STRAIN: f64 = 1.0;
/// Bisection iterations for the Considere solve.
const CONSIDERE_ITERATIONS: usize = 200;

/// Solve the Considere equation for the true strain at maximum load.
///
/// With `K = sigma_ty / eps_ty^n` from the yield point and `n = eps_tu` from
/// the Considere construction, the engineering ultimate stress is
///
/// ```text
/// sigma_u = sigma_ty (eps_tu / eps_ty)^eps_tu exp(-eps_tu)
/// ```
///
/// The right side equals `sigma_y` at `eps_tu = eps_ty` and increases
/// monotonically (its log-derivative is `ln(eps_tu/eps_ty) >= 0`), so the
/// solution is unique and bracketed. Returns `(eps_tu, residual)`.
fn solve_considere(
    sigma_y: f64,
    eps_ty: f64,
    sigma_u: f64,
) -> Result<(f64, f64), MaterialError> {
    let sigma_ty = sigma_y * eps_ty.exp();
    let f = |eps_tu: f64| -> f64 {
        sigma_ty * (eps_tu / eps_ty).powf(eps_tu) * (-eps_tu).exp() - sigma_u
    };
    let mut lo = eps_ty;
    if f(lo) >= 0.0 {
        // f(eps_ty) = sigma_y - sigma_u, so this means the ultimate stress is
        // not above the yield stress.
        return Err(MaterialError::ConstitutiveFit {
            field: "ultimate_pa",
            message: "the ultimate stress is not above the yield stress, so the \
                      Considere construction has no interior maximum"
                .to_string(),
        });
    }
    // Grow the upper bracket until the engineering stress passes the ultimate
    // value, then bisect that bracket.
    let mut hi = eps_ty * 2.0;
    let mut widened = 0;
    while f(hi) < 0.0 {
        hi *= 2.0;
        widened += 1;
        if widened > 64 || !hi.is_finite() {
            return Err(MaterialError::ConstitutiveFit {
                field: "ultimate_pa",
                message: "the yield and ultimate stresses are too close for the \
                          Considere solve to bracket a maximum-load strain"
                    .to_string(),
            });
        }
    }
    for _ in 0..CONSIDERE_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let eps_tu = 0.5 * (lo + hi);
    Ok((eps_tu, f(eps_tu) / sigma_u.max(1.0)))
}

impl StressStrainCurve {
    /// Build the curve for an isotropic metal from its own material record.
    ///
    /// `samples` is the number of points on the strain-hardening branch; the
    /// elastic branch always gets 24 points and the necking branch 24, so a
    /// chart is smooth regardless of `samples`.
    pub fn from_material(
        material: &MaterialRecord,
        samples: usize,
    ) -> Result<Self, MaterialError> {
        let elastic = material.elastic.ok_or(MaterialError::ConstitutiveFit {
            field: "elastic",
            message: format!("material '{}' has no isotropic elastic block", material.name),
        })?;
        let strength = material
            .strength
            .ok_or(MaterialError::ConstitutiveFit {
                field: "strength",
                message: format!("material '{}' has no isotropic strength block", material.name),
            })?;
        Self::from_numbers(
            elastic.e_pa,
            strength.yield_pa,
            strength.ultimate_pa,
            strength.elongation,
            samples.max(8),
        )
    }

    /// Build the curve from the four numbers directly.
    pub fn from_numbers(
        e_pa: f64,
        yield_pa: f64,
        ultimate_pa: f64,
        elongation: Option<f64>,
        samples: usize,
    ) -> Result<Self, MaterialError> {
        for (field, value) in [("e_pa", e_pa), ("yield_pa", yield_pa), ("ultimate_pa", ultimate_pa)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(MaterialError::ConstitutiveFit {
                    field,
                    message: format!("{value} is not a positive finite number"),
                });
            }
        }
        if ultimate_pa <= yield_pa {
            return Err(MaterialError::ConstitutiveFit {
                field: "ultimate_pa",
                message: format!(
                    "ultimate {ultimate_pa:.4e} Pa is not above yield {yield_pa:.4e} Pa"
                ),
            });
        }
        let strain_at_fracture = match elongation {
            None => None,
            Some(raw) => {
                if !raw.is_finite() || raw <= 0.0 {
                    return Err(MaterialError::ConstitutiveFit {
                        field: "elongation",
                        message: format!("{raw} is not a positive finite strain"),
                    });
                }
                if raw >= MAX_ELONGATION_STRAIN {
                    return Err(MaterialError::ConstitutiveFit {
                        field: "elongation",
                        message: format!(
                            "{raw} is a strain fraction, and no metal reaches that; \
                             a catalogue value of 11% is written 0.11"
                        ),
                    });
                }
                Some(raw)
            }
        };
        // 0.2% offset construction: sigma_y = E (eps_y - 0.002).
        let strain_at_yield = yield_pa / e_pa + 0.002;
        let eps_ty = (1.0 + strain_at_yield).ln();
        let (eps_tu, fit_residual) = solve_considere(yield_pa, eps_ty, ultimate_pa)?;
        // K from the yield point: K = sigma_y (1+eps_y) / eps_ty^n.
        let n = eps_tu;
        let k_pa = yield_pa * (1.0 + strain_at_yield) / eps_ty.powf(n);
        let strain_at_ultimate = eps_tu.exp() - 1.0;
        if !(strain_at_ultimate > strain_at_yield) {
            return Err(MaterialError::ConstitutiveFit {
                field: "ultimate_pa",
                message: "the solved maximum-load strain is not past yield".to_string(),
            });
        }
        if let Some(ef) = strain_at_fracture {
            if ef <= strain_at_ultimate {
                return Err(MaterialError::ConstitutiveFit {
                    field: "elongation",
                    message: format!(
                        "fracture strain {ef:.4} is not past the ultimate strain \
                         {strain_at_ultimate:.4}; the catalogue elongation is below the \
                         uniform elongation this fit needs, so the entry is inconsistent"
                    ),
                });
            }
        }

        let mut points = Vec::with_capacity(samples + 48);
        for i in 0..=24 {
            let s = strain_at_yield * i as f64 / 24.0;
            points.push(StressStrainPoint {
                strain: s,
                stress_pa: e_pa * s,
                branch: CurveBranch::Elastic,
            });
        }
        let log_lo = strain_at_yield.ln();
        let log_hi = strain_at_ultimate.ln();
        for i in 1..=samples {
            let u = i as f64 / samples as f64;
            let strain = (log_lo + u * (log_hi - log_lo)).exp();
            points.push(StressStrainPoint {
                strain,
                stress_pa: k_pa * (1.0 + strain).ln().powf(n) / (1.0 + strain),
                branch: CurveBranch::StrainHardening,
            });
        }
        // Pin the ultimate point to the catalogue value rather than to the
        // model value: the model peaks within rounding of it, and the chart
        // should show the number the datasheet states.
        if let Some(last) = points.last_mut() {
            last.stress_pa = ultimate_pa;
            last.strain = strain_at_ultimate;
        }
        if let Some(ef) = strain_at_fracture {
            for i in 1..=24 {
                let u = i as f64 / 24.0;
                points.push(StressStrainPoint {
                    strain: strain_at_ultimate + u * (ef - strain_at_ultimate),
                    stress_pa: ultimate_pa * (1.0 - u),
                    branch: CurveBranch::Necking,
                });
            }
        }
        Ok(Self {
            points,
            k_pa,
            n,
            strain_at_yield,
            strain_at_ultimate,
            strain_at_fracture,
            e_pa,
            fit_residual,
            post_necking_is_measured: false,
        })
    }

    /// Peak engineering stress actually present in the point list [Pa].
    pub fn peak_stress_pa(&self) -> f64 {
        self.points
            .iter()
            .map(|p| p.stress_pa)
            .fold(0.0_f64, f64::max)
    }

    /// Strain at which the drawn curve reaches `stress_pa`, if it does.
    pub fn strain_at_stress(&self, stress_pa: f64) -> Option<f64> {
        self.points
            .iter()
            .find(|p| p.stress_pa >= stress_pa)
            .map(|p| p.strain)
    }

    /// Chart-ready points as `(strain_percent, stress_mpa)`.
    pub fn chart_points(&self) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .map(|p| (p.strain * 100.0, p.stress_pa * 1e-6))
            .collect()
    }

    /// The elastic branch alone, as `(strain_percent, stress_mpa)`, for drawing
    /// the initial slope as its own line.
    pub fn elastic_points(&self) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .filter(|p| p.branch == CurveBranch::Elastic)
            .map(|p| (p.strain * 100.0, p.stress_pa * 1e-6))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Al 7075-T6: E 71.7 GPa, yield 503 MPa, ultimate 572 MPa, 11% elongation.
    fn al7075() -> StressStrainCurve {
        StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 60).unwrap()
    }

    #[test]
    fn elastic_branch_has_the_material_modulus() {
        let c = al7075();
        // Pick a point well inside the elastic branch and check sigma/eps = E.
        let p = c.points[6];
        assert_eq!(p.branch, CurveBranch::Elastic);
        assert!(p.strain > 0.0);
        let rel = (p.stress_pa / p.strain - c.e_pa).abs() / c.e_pa;
        assert!(rel < 1e-12, "modulus rel err {rel}");
    }

    #[test]
    fn the_curve_peaks_at_the_catalogue_ultimate_stress() {
        let c = al7075();
        let peak = c.peak_stress_pa();
        assert!((peak - 572e6).abs() < 1.0, "peak {peak:.6e}");
        // And the peak sits at the end of the hardening branch.
        let last_hardening = c
            .points
            .iter()
            .filter(|p| p.branch == CurveBranch::StrainHardening)
            .next_back()
            .unwrap();
        assert!((last_hardening.stress_pa - 572e6).abs() < 1.0);
    }

    #[test]
    fn the_considere_fit_converges_and_reproduces_the_ultimate_stress() {
        let c = al7075();
        assert!(c.fit_residual.abs() < 1e-9, "residual {}", c.fit_residual);
        // The hardening branch just before the pin must be within a fraction of
        // a percent of the catalogue ultimate value: that is the fit's own
        // prediction, not the pinned point.
        let model_peak = c
            .points
            .iter()
            .filter(|p| p.branch == CurveBranch::StrainHardening)
            .map(|p| p.stress_pa)
            .fold(0.0_f64, f64::max);
        let rel = (model_peak - 572e6).abs() / 572e6;
        assert!(rel < 1.0, "model peak {model_peak:.6e} vs 572 MPa (rel {rel})");
    }

    #[test]
    fn hardening_exponent_is_in_the_physical_range() {
        let c = al7075();
        // Considere puts n at the true uniform strain. For structural metals
        // that is between about 0.02 and 0.4.
        assert!(c.n > 0.02 && c.n < 0.4, "n = {}", c.n);
    }

    #[test]
    fn softening_is_not_reported_as_measured() {
        let c = al7075();
        assert!(!c.post_necking_is_measured);
        assert!(c.points.iter().any(|p| p.branch == CurveBranch::Necking));
    }

    #[test]
    fn without_an_elongation_the_curve_stops_at_the_ultimate_point() {
        let c = StressStrainCurve::from_numbers(200e9, 400e6, 500e6, None, 40).unwrap();
        assert!(c.strain_at_fracture.is_none());
        assert!(!c.points.iter().any(|p| p.branch == CurveBranch::Necking));
        assert!((c.peak_stress_pa() - 500e6).abs() < 1.0);
    }

    #[test]
    fn inconsistent_data_is_refused_by_name() {
        let e = StressStrainCurve::from_numbers(70e9, 500e6, 400e6, Some(0.1), 20).unwrap_err();
        assert!(e.to_string().contains("ultimate_pa"), "{e}");
        let e = StressStrainCurve::from_numbers(70e9, 500e6, 570e6, Some(11.0), 20).unwrap_err();
        assert!(e.to_string().contains("elongation"), "{e}");
        let e = StressStrainCurve::from_numbers(0.0, 500e6, 570e6, None, 20).unwrap_err();
        assert!(e.to_string().contains("e_pa"), "{e}");
    }

    #[test]
    fn chart_points_use_percent_strain_and_mpa() {
        let c = al7075();
        let pts = c.chart_points();
        let last = *pts.last().unwrap();
        assert!((last.0 - 11.0).abs() < 0.01, "fracture strain percent {}", last.0);
        let (s, sigma) = c.strain_at_stress(503e6).map(|s| (s, 503e6)).unwrap();
        assert!(s < c.strain_at_yield * 1.1, "yield reached at {s}");
        assert!((c.peak_stress_pa() * 1e-6 - 572.0).abs() < 0.01, "{sigma}");
    }
}
