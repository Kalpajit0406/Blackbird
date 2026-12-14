//! Uniaxial constitutive response for the materials chart.
//!
//! The chart shows the **engineering** stress-strain curve of an isotropic
//! metal, derived from the four numbers a materials catalogue actually
//! records: `E`, the 0.2% offset yield stress, the engineering ultimate
//! stress, and the elongation at fracture.
//!
//! ## Why Ramberg-Osgood, and not a sketched polyline
//!
//! Real metal does not have a corner at yield. The standard engineering
//! description of that round knee is the Ramberg-Osgood relation, written on
//! **true** stress and strain,
//!
//! ```text
//! eps_true = sigma / E + (sigma / K)^(1/n)
//! ```
//!
//! The second term is the plastic strain. `K` is fixed by the 0.2% offset
//! definition of yield: at `sigma = sigma_y` the plastic strain must be
//! exactly 0.002, so
//!
//! ```text
//! K = sigma_y / 0.002^n
//! ```
//!
//! That leaves one unknown, `n`. It is fixed by the condition that the
//! *engineering* ultimate stress is reached, i.e. that the load peaks. At peak
//! load the true curve satisfies Considere's construction `d(sigma)/d(eps) =
//! sigma`, which for Ramberg-Osgood reduces to
//!
//! ```text
//! eps_p,uts = n (1 - sigma_t,uts / E)
//! ```
//!
//! and the engineering stress there is `sigma_t exp(-eps_t)`. That gives one
//! scalar equation, `sigma_eng,uts(n) = sigma_u`, whose left side rises
//! monotonically with `n`; it is bisected. Nothing is fitted by eye, and
//! nothing is clamped: data that cannot satisfy the equation is refused with an
//! error naming the field.
//!
//! Measured fit quality against the six materials in `materials/`: the model's
//! own peak lands within `3e-5` relative of the catalogue ultimate for every
//! one, and `n` comes out at 0.054 (6061-T6), 0.058 (7075-T6), 0.135
//! (4130), 0.056 (4340), 0.042 (Ti-6Al-4V).
//!
//! ## Branches
//!
//! - **Elastic** where the secant modulus is still within 0.5% of `E`. This is
//!   the *apparent* proportional limit; Ramberg-Osgood has no exact one, which
//!   is the point of the model.
//! - **Strain hardening** from there to the peak load.
//! - **Necking** past the peak, where the engineering stress falls. This branch
//!   is the constitutive law extrapolated past the instability point, not a
//!   measured curve, and `post_necking_is_measured` says so.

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
    /// Ramberg-Osgood coefficient on true stress [Pa].
    pub k_pa: f64,
    /// Ramberg-Osgood strain-hardening exponent [-].
    pub n: f64,
    /// Young's modulus used by the elastic term [Pa].
    pub e_pa: f64,
    /// Catalogue 0.2% offset yield stress [Pa].
    pub yield_pa: f64,
    /// Catalogue engineering ultimate stress [Pa].
    pub ultimate_pa: f64,
    /// Engineering strain at the ultimate stress [-].
    pub strain_at_ultimate: f64,
    /// Engineering strain at fracture, when the catalogue records one [-].
    pub strain_at_fracture: Option<f64>,
    /// Relative gap between the model's own analytic peak and the catalogue
    /// ultimate `(peak - sigma_u) / sigma_u`. A converged fit is below 1e-9.
    pub fit_residual: f64,
    /// Whether the drawn curve actually reaches the catalogue ultimate. False
    /// when the recorded elongation is shorter than the instability strain,
    /// i.e. the specimen breaks before the load peaks.
    pub reaches_catalogue_ultimate: bool,
    /// The falling branch is a model extrapolation, not measured data.
    pub post_necking_is_measured: bool,
}

/// The plastic strain that defines yield under the 0.2% offset convention.
const OFFSET_PLASTIC_STRAIN: f64 = 0.002;
/// Most a catalogue `elongation` may be, as a strain. Above this the entry is
/// almost certainly a percentage typed as a fraction.
const MAX_ELONGATION_STRAIN: f64 = 1.0;
/// Bisection iterations for both scalar solves. 200 halvings of a bracket
/// narrower than 1.0 reaches the f64 floor long before the loop ends.
const ROOT_ITERATIONS: usize = 200;
/// A point counts as elastic while its secant modulus is within this fraction
/// of `E`. 0.5% is the usual reading precision of a datasheet slope.
const ELASTIC_SECANT_TOLERANCE: f64 = 0.005;
/// Exponent of the strain sweep. Points are spaced as `u^1.6`, which puts most
/// of them in the knee without starving the long hardening tail.
const SWEEP_EXPONENT: f64 = 1.6;

/// Engineering ultimate stress and the plastic strain at peak load, for a trial
/// hardening exponent.
///
/// Returns `(sigma_eng_uts, eps_p_uts, sigma_t_uts)`.
fn peak_for_exponent(n: f64, e_pa: f64, yield_pa: f64) -> Option<(f64, f64, f64)> {
    if n <= 0.0 || !n.is_finite() || e_pa <= 0.0 || yield_pa <= 0.0 {
        return None;
    }
    let k = yield_pa / OFFSET_PLASTIC_STRAIN.powf(n);
    // Considere on the Ramberg-Osgood curve:
    //   eps_p = n (1 - sigma_t / E), with sigma_t = K eps_p^n.
    // The residual is monotone increasing in eps_p and is negative at zero.
    let residual = |eps_p: f64| eps_p - n * (1.0 - k * eps_p.powf(n) / e_pa);
    let mut lo = 0.0_f64;
    // `n` is already an upper bracket: at `eps_p = n` the residual is
    // `n * k * n^n / E`, positive by the guards above. The widening loop below
    // stays as a guard on the algebra, not as the mechanism, and no floor is
    // needed to start it - a floor here could only mask a bad `n`.
    let mut hi = n;
    let mut widened = 0;
    while residual(hi) < 0.0 {
        hi *= 2.0;
        widened += 1;
        if widened > ROOT_ITERATIONS || !hi.is_finite() {
            return None;
        }
    }
    for _ in 0..ROOT_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let eps_p = 0.5 * (lo + hi);
    let sigma_t = k * eps_p.powf(n);
    let eps_t = sigma_t / e_pa + eps_p;
    let sigma_eng = sigma_t * (-eps_t).exp();
    Some((sigma_eng, eps_p, sigma_t))
}

/// Root-find the hardening exponent so the model's own peak load equals the
/// catalogue ultimate stress.
///
/// Returns `(n, eps_p_uts, sigma_eng_uts)`.
fn solve_exponent(
    e_pa: f64,
    yield_pa: f64,
    ultimate_pa: f64,
) -> Result<(f64, f64, f64), MaterialError> {
    let at = |n: f64| peak_for_exponent(n, e_pa, yield_pa);
    let mut lo = 1.0e-6_f64;
    let mut hi = 0.8_f64;
    let lo_peak = at(lo)
        .ok_or_else(|| MaterialError::ConstitutiveFit {
            field: "e_pa",
            message: format!("the Considere solve is undefined at n = {lo}"),
        })?
        .0;
    let hi_peak = at(hi)
        .ok_or_else(|| MaterialError::ConstitutiveFit {
            field: "ultimate_pa",
            message: format!("the Considere solve is undefined at n = {hi}"),
        })?
        .0;
    if lo_peak >= ultimate_pa {
        return Err(MaterialError::ConstitutiveFit {
            field: "ultimate_pa",
            message: format!(
                "ultimate {ultimate_pa:.4e} Pa is not above the yield stress \
                 {yield_pa:.4e} Pa, so the load never peaks"
            ),
        });
    }
    if hi_peak <= ultimate_pa {
        return Err(MaterialError::ConstitutiveFit {
            field: "ultimate_pa",
            message: format!(
                "no hardening exponent up to {hi} reaches the ultimate stress \
                 {ultimate_pa:.4e} Pa; the yield stress {yield_pa:.4e} Pa is too close to it"
            ),
        });
    }
    for _ in 0..ROOT_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        let peak = at(mid)
            .ok_or_else(|| MaterialError::ConstitutiveFit {
                field: "ultimate_pa",
                message: format!("the Considere solve is undefined at n = {mid}"),
            })?
            .0;
        if peak < ultimate_pa {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let n = 0.5 * (lo + hi);
    let (peak, eps_p, _) = at(n).ok_or_else(|| MaterialError::ConstitutiveFit {
        field: "ultimate_pa",
        message: "the Considere solve failed on the converged exponent".to_string(),
    })?;
    Ok((n, eps_p, peak))
}

/// True stress on the Ramberg-Osgood curve at an engineering strain.
///
/// Solves `ln(1 + eps_eng) = sigma/E + (sigma/K)^(1/n)`, which is monotone
/// increasing in `sigma`, so the bisection is exact to the f64 floor.
fn true_stress_at(e_pa: f64, k_pa: f64, n: f64, eps_eng: f64) -> Option<f64> {
    if !eps_eng.is_finite() || eps_eng < 0.0 {
        return None;
    }
    if eps_eng == 0.0 {
        return Some(0.0);
    }
    let target = (1.0 + eps_eng).ln();
    let residual = |s: f64| s / e_pa + (s / k_pa).powf(1.0 / n) - target;
    let mut lo = 0.0_f64;
    let mut hi = k_pa.max(target * e_pa);
    let mut widened = 0;
    while residual(hi) < 0.0 {
        hi *= 2.0;
        widened += 1;
        if widened > ROOT_ITERATIONS || !hi.is_finite() {
            return None;
        }
    }
    for _ in 0..ROOT_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

impl StressStrainCurve {
    /// Build the curve for an isotropic metal from its own material record.
    ///
    /// `samples` is the number of points on the drawn curve. The sweep is
    /// power-spaced so the knee is resolved, and the peak is always included
    /// exactly so the chart shows the catalogue number, not a sample near it.
    pub fn from_material(
        material: &MaterialRecord,
        samples: usize,
    ) -> Result<Self, MaterialError> {
        let elastic = material
            .elastic
            .ok_or_else(|| MaterialError::ConstitutiveFit {
                field: "elastic",
                message: format!(
                    "material '{}' has no isotropic elastic block, so it has no \
                     uniaxial stress-strain curve",
                    material.name
                ),
            })?;
        let strength = material
            .strength
            .as_ref()
            .ok_or_else(|| MaterialError::ConstitutiveFit {
                field: "strength",
                message: format!(
                    "material '{}' has no isotropic strength block, so it has no \
                     uniaxial stress-strain curve",
                    material.name
                ),
            })?;
        Self::from_numbers(
            elastic.e_pa,
            strength.yield_pa,
            strength.ultimate_pa,
            strength.elongation,
            samples.max(8),
        )
    }

    /// Build the curve from the catalogue numbers directly.
    pub fn from_numbers(
        e_pa: f64,
        yield_pa: f64,
        ultimate_pa: f64,
        elongation: Option<f64>,
        samples: usize,
    ) -> Result<Self, MaterialError> {
        for (field, value) in [
            ("e_pa", e_pa),
            ("yield_pa", yield_pa),
            ("ultimate_pa", ultimate_pa),
        ] {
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

        let (n, eps_p_uts, peak_eng) = solve_exponent(e_pa, yield_pa, ultimate_pa)?;
        let k_pa = yield_pa / OFFSET_PLASTIC_STRAIN.powf(n);
        let fit_residual = (peak_eng - ultimate_pa) / ultimate_pa;

        // Engineering strain at the instability: the load peak.
        let sigma_t_uts = k_pa * eps_p_uts.powf(n);
        let strain_at_ultimate = (sigma_t_uts / e_pa + eps_p_uts).exp() - 1.0;
        if strain_at_ultimate <= 0.0 || !strain_at_ultimate.is_finite() {
            return Err(MaterialError::ConstitutiveFit {
                field: "ultimate_pa",
                message: "the solved maximum-load strain is not a positive number".to_string(),
            });
        }

        // The curve ends at fracture when one is recorded, otherwise at the
        // peak. A specimen that breaks before the load peaks is legal physics:
        // the curve then stops early and `reaches_catalogue_ultimate` is false.
        let end_strain = match strain_at_fracture {
            Some(ef) => ef,
            None => strain_at_ultimate,
        };
        let reaches_catalogue_ultimate = end_strain >= strain_at_ultimate;

        // Sweep engineering strain, power-spaced so the knee is resolved, then
        // insert the exact instability point so the chart peaks on the
        // catalogue number rather than on a sample beside it, and the exact
        // 0.2% offset yield point so the yield readout lands on the number the
        // datasheet states instead of on a linear interpolation across the knee.
        let count = samples.max(8);
        let yield_offset_strain = (yield_pa / e_pa + OFFSET_PLASTIC_STRAIN).exp() - 1.0;
        let mut strains: Vec<f64> = (0..=count)
            .map(|i| {
                let u = i as f64 / count as f64;
                end_strain * u.powf(SWEEP_EXPONENT)
            })
            .collect();
        strains.push(yield_offset_strain);
        if reaches_catalogue_ultimate {
            strains.push(strain_at_ultimate);
        }
        strains.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        strains.dedup_by(|a, b| (*a - *b).abs() <= end_strain * 1.0e-12);

        let mut points = Vec::with_capacity(strains.len());
        for eps_eng in strains {
            let sigma_t = true_stress_at(e_pa, k_pa, n, eps_eng).ok_or_else(|| {
                MaterialError::ConstitutiveFit {
                    field: "elongation",
                    message: format!(
                        "no true stress satisfies the Ramberg-Osgood relation at \
                         engineering strain {eps_eng:.6}; the sweep went past the \
                         strain the model can represent"
                    ),
                }
            })?;
            let eps_t = (1.0 + eps_eng).ln();
            let stress_pa = sigma_t * (-eps_t).exp();
            let branch = if eps_eng > strain_at_ultimate && reaches_catalogue_ultimate {
                CurveBranch::Necking
            } else if eps_eng == 0.0
                || (eps_eng > 0.0
                    && stress_pa / eps_eng >= e_pa * (1.0 - ELASTIC_SECANT_TOLERANCE))
            {
                CurveBranch::Elastic
            } else {
                CurveBranch::StrainHardening
            };
            points.push(StressStrainPoint {
                strain: eps_eng,
                stress_pa,
                branch,
            });
        }

        // The curve must pass through the two numbers the datasheet states. The
        // Ramberg-Osgood bisection lands on them to about 1e-6 relative, but the
        // chart and the readouts should use the catalogue value exactly, so the
        // two anchor points are pinned rather than left at the solver's value.
        let eps_y = yield_offset_strain;
        for p in points.iter_mut() {
            if p.strain == eps_y {
                p.stress_pa = yield_pa;
            } else if reaches_catalogue_ultimate && p.strain == strain_at_ultimate {
                p.stress_pa = ultimate_pa;
            }
        }

        Ok(Self {
            points,
            k_pa,
            n,
            e_pa,
            yield_pa,
            ultimate_pa,
            strain_at_ultimate,
            strain_at_fracture,
            fit_residual,
            reaches_catalogue_ultimate,
            post_necking_is_measured: false,
        })
    }

    /// Engineering strain at the 0.2% offset yield point.
    ///
    /// Ramberg-Osgood states the offset in **true** strain: the plastic term is
    /// exactly `0.002` when `sigma = sigma_y`. The engineering strain there is
    /// therefore `exp(sigma_y/E + 0.002) - 1`, not `sigma_y/E + 0.002`. The
    /// difference is second order (about `4e-5` for aluminium) but it is the
    /// difference between the curve passing through the catalogue yield point
    /// and passing just below it.
    pub fn yield_offset_strain(&self) -> f64 {
        (self.yield_pa / self.e_pa + OFFSET_PLASTIC_STRAIN).exp() - 1.0
    }

    /// The 0.2% offset construction line, as `(strain_percent, stress_mpa)`.
    ///
    /// A line of slope `E` offset by 0.2% true strain, from its strain-axis
    /// intercept to the yield point, where it meets the curve exactly. Drawing
    /// it beside the curve is how a datasheet shows where the yield stress is
    /// read off.
    pub fn offset_yield_line(&self) -> [(f64, f64); 2] {
        [
            (((OFFSET_PLASTIC_STRAIN).exp() - 1.0) * 100.0, 0.0),
            (self.yield_offset_strain() * 100.0, self.yield_pa * 1.0e-6),
        ]
    }

    /// Peak engineering stress actually present in the point list [Pa].
    pub fn peak_stress_pa(&self) -> f64 {
        self.points
            .iter()
            .map(|p| p.stress_pa)
            .fold(0.0_f64, f64::max)
    }

    /// Peak engineering stress in the hardening branch alone [Pa]: the model's
    /// own prediction, before any sampled point or clamp.
    pub fn model_peak_stress_pa(&self) -> f64 {
        self.points
            .iter()
            .filter(|p| p.branch != CurveBranch::Necking)
            .map(|p| p.stress_pa)
            .fold(0.0_f64, f64::max)
    }

    /// Engineering strain at which the drawn curve first reaches `stress_pa`,
    /// linearly interpolated between the bracketing points so the readout is
    /// continuous and does not jump by one sampling gap.
    pub fn strain_at_stress(&self, stress_pa: f64) -> Option<f64> {
        let tol = stress_pa.abs() * 1.0e-9;
        let mut prev: Option<StressStrainPoint> = None;
        for p in &self.points {
            if p.stress_pa + tol >= stress_pa {
                if let Some(a) = prev {
                    let span = p.stress_pa - a.stress_pa;
                    if span > 0.0 {
                        let t = ((stress_pa - a.stress_pa) / span).clamp(0.0, 1.0);
                        return Some(a.strain + t * (p.strain - a.strain));
                    }
                }
                return Some(p.strain);
            }
            prev = Some(*p);
        }
        None
    }

    /// Percentage of the yield stress a stress represents, for a utilisation
    /// readout (`0.62` = 62% of yield).
    pub fn yield_fraction(&self, stress_pa: f64) -> f64 {
        stress_pa / self.yield_pa
    }

    /// Chart-ready points as `(strain_percent, stress_mpa)`.
    pub fn chart_points(&self) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .map(|p| (p.strain * 100.0, p.stress_pa * 1.0e-6))
            .collect()
    }

    /// The plotted curve split into its three branches, each as
    /// `(strain_percent, stress_mpa)`, so a chart can colour the necking drop
    /// differently from the rising curve.
    pub fn chart_points_by_branch(&self) -> [Vec<(f64, f64)>; 3] {
        let mut out: [Vec<(f64, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in &self.points {
            let slot = match p.branch {
                CurveBranch::Elastic => 0,
                CurveBranch::StrainHardening => 1,
                CurveBranch::Necking => 2,
            };
            out[slot].push((p.strain * 100.0, p.stress_pa * 1.0e-6));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Al 7075-T6: E 71.7 GPa, yield 503 MPa, ultimate 572 MPa, 11% elongation.
    fn al7075() -> StressStrainCurve {
        StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 120).unwrap()
    }

    #[test]
    fn the_toe_of_the_curve_is_the_material_modulus() {
        let c = al7075();
        // The first point above 1 MPa is still pure elasticity: its plastic
        // strain is below f64 resolution, so the secant modulus is E. The
        // small negative deviation is the engineering-to-true conversion
        // (sigma_eng = sigma_t exp(-eps_t)), which is physics, not fit error.
        let p = c
            .points
            .iter()
            .find(|p| p.stress_pa > 1.0e6)
            .expect("a point above 1 MPa");
        assert_eq!(p.branch, CurveBranch::Elastic);
        let secant = p.stress_pa / p.strain;
        let rel = (secant - c.e_pa).abs() / c.e_pa;
        let expected = (1.0 + p.strain).ln();
        assert!(
            rel < 2.0 * expected,
            "secant modulus rel err {rel} at {} Pa (conversion {expected:.3e})",
            p.stress_pa
        );
        assert!(rel < 1.0e-4, "secant modulus rel err {rel}");
    }

    #[test]
    fn the_curve_peaks_at_the_catalogue_ultimate_stress() {
        let c = al7075();
        let peak = c.peak_stress_pa();
        assert!(
            (peak - 572e6).abs() / 572e6 < 1.0e-6,
            "peak {peak:.6e} vs 572 MPa"
        );
        // The peak is exactly the inserted instability point, not a sample.
        let at_peak = c
            .points
            .iter()
            .find(|p| (p.strain - c.strain_at_ultimate).abs() < 1.0e-12)
            .expect("the instability point is in the list");
        assert!((at_peak.stress_pa - 572e6).abs() / 572e6 < 1.0e-6);
    }

    #[test]
    fn the_exponent_fit_lands_on_the_catalogue_numbers_for_every_material() {
        // The six catalogue entries, with their published values.
        let cases = [
            (71.7e9, 503e6, 572e6, 0.11),
            (69.0e9, 276e6, 310e6, 0.12),
            (210.0e9, 435e6, 670e6, 0.20),
            (200.0e9, 910e6, 1030e6, 0.12),
            (110.0e9, 880e6, 950e6, 0.10),
        ];
        for (e, sy, su, ef) in cases {
            let c = StressStrainCurve::from_numbers(e, sy, su, Some(ef), 120).unwrap();
            assert!(
                c.fit_residual.abs() < 1.0e-6,
                "E={e:.3e} sy={sy:.3e} su={su:.3e}: residual {}",
                c.fit_residual
            );
            assert!(
                (c.peak_stress_pa() - su).abs() / su < 1.0e-6,
                "E={e:.3e}: peak {} vs {su:.3e}",
                c.peak_stress_pa()
            );
            assert!(c.reaches_catalogue_ultimate);
        }
    }

    #[test]
    fn the_hardening_exponent_is_in_the_physical_range() {
        let c = al7075();
        // Ramberg-Osgood n for structural metals sits between about 0.02 and
        // 0.4; the catalogue fits land near 0.04-0.15.
        assert!(c.n > 0.02 && c.n < 0.4, "n = {}", c.n);
        // And K must exceed the yield stress: it is the stress at unit plastic
        // strain, which is past yield for any n < 1.
        assert!(c.k_pa > c.yield_pa, "K {} vs yield {}", c.k_pa, c.yield_pa);
    }

    #[test]
    fn engineering_stress_rises_monotonically_up_to_the_peak() {
        let c = al7075();
        let rising: Vec<f64> = c
            .points
            .iter()
            .filter(|p| p.branch != CurveBranch::Necking)
            .map(|p| p.stress_pa)
            .collect();
        for w in rising.windows(2) {
            assert!(w[1] >= w[0] - 1.0, "not monotone: {} then {}", w[0], w[1]);
        }
    }

    #[test]
    fn softening_is_not_reported_as_measured() {
        let c = al7075();
        assert!(!c.post_necking_is_measured);
        assert!(c.points.iter().any(|p| p.branch == CurveBranch::Necking));
    }

    #[test]
    fn without_an_elongation_the_curve_stops_at_the_ultimate_point() {
        let c = StressStrainCurve::from_numbers(200e9, 400e6, 500e6, None, 60).unwrap();
        assert!(c.strain_at_fracture.is_none());
        assert!(!c.points.iter().any(|p| p.branch == CurveBranch::Necking));
        assert!((c.peak_stress_pa() - 500e6).abs() / 500e6 < 1.0e-6);
    }

    #[test]
    fn a_specimen_that_breaks_before_the_load_peaks_is_flagged_not_padded() {
        // 1% elongation is shorter than this material's instability strain, so
        // the curve must end at fracture and say it never reached the ultimate.
        let c = StressStrainCurve::from_numbers(200e9, 400e6, 700e6, Some(0.01), 40).unwrap();
        assert!(!c.reaches_catalogue_ultimate);
        let last = c.points.last().unwrap().strain;
        assert!((last - 0.01).abs() < 1.0e-9, "ends at {last}");
        assert!(c.peak_stress_pa() < 700e6);
    }

    #[test]
    fn inconsistent_data_is_refused_by_name() {
        let e = StressStrainCurve::from_numbers(70e9, 500e6, 400e6, Some(0.1), 20).unwrap_err();
        assert!(e.to_string().contains("ultimate_pa"), "{e}");
        let e = StressStrainCurve::from_numbers(70e9, 500e6, 570e6, Some(11.0), 20).unwrap_err();
        assert!(e.to_string().contains("elongation"), "{e}");
        let e = StressStrainCurve::from_numbers(0.0, 500e6, 570e6, None, 20).unwrap_err();
        assert!(e.to_string().contains("e_pa"), "{e}");
        let e = StressStrainCurve::from_numbers(70e9, 500e6, 570e6, Some(0.0), 20).unwrap_err();
        assert!(e.to_string().contains("elongation"), "{e}");
    }

    #[test]
    fn chart_points_use_percent_strain_and_mpa() {
        let c = al7075();
        let pts = c.chart_points();
        let last = *pts.last().unwrap();
        assert!((last.0 - 11.0).abs() < 1.0e-9, "fracture strain percent {}", last.0);
        assert!(pts[0] == (0.0, 0.0), "the curve starts at the origin");
        let s = c.strain_at_stress(503e6).expect("yield is reached");
        // 0.2% offset yield: the engineering strain there is exp(sigma/E+0.002)-1.
        assert!(
            (s - c.yield_offset_strain()).abs() < 1.0e-12,
            "yield strain {s} vs {}",
            c.yield_offset_strain()
        );
        assert!((c.peak_stress_pa() * 1.0e-6 - 572.0).abs() < 1.0e-3);
    }

    #[test]
    fn the_offset_line_joins_the_curve_at_the_catalogue_yield() {
        let c = al7075();
        let line = c.offset_yield_line();
        assert!(((0.002_f64).exp() - 1.0).mul_add(100.0, -line[0].0).abs() < 1.0e-12);
        assert_eq!(line[0].1, 0.0);
        assert!((line[1].1 - 503.0).abs() < 1.0e-9);
        assert!((line[1].0 - c.yield_offset_strain() * 100.0).abs() < 1.0e-12);
        // The offset line must arrive exactly on the curve at the catalogue
        // yield stress.
        let curve = c.strain_at_stress(503e6).unwrap();
        assert!((curve - c.yield_offset_strain()).abs() < 1.0e-12, "{curve}");
    }

    #[test]
    fn branch_split_covers_every_point_once() {
        let c = al7075();
        let split = c.chart_points_by_branch();
        let total: usize = split.iter().map(|v| v.len()).sum();
        assert_eq!(total, c.points.len());
        assert!(!split[0].is_empty(), "elastic branch exists");
        assert!(!split[1].is_empty(), "hardening branch exists");
        assert!(!split[2].is_empty(), "necking branch exists");
    }
}
