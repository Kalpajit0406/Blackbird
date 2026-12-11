//! 3-component atmospheric wind field (Job C of the approved audit plan).
//!
//! A deterministic, seeded field with:
//! - power-law (and log-law) mean-wind shear with height (ABL profile),
//! - Dryden-style longitudinal/lateral/vertical turbulence spectra shaped
//!   by first-order filters (the temporal Dryden form, as in `gust.rs`),
//! - von Karman option via a second-order filter per component.
//!
//! The field is sampled at a point and time: `sample(x,y,z,t)` advances the
//! internal filters deterministically. For a statistics-preserving sample
//! stream use `step` at a fixed query point. The same seed and the same
//! call sequence reproduce the same field bit-for-bit.
//!
//! References: MIL-F-8785C Dryden spectra; IEC 61400-1 Kaimal/von Karman
//! component ratios sigma_u:sigma_v:sigma_w = 1:0.8:0.5 (used only for the
//! default component allocation, the sigmas are explicit parameters).

use serde::{Deserialize, Serialize};

/// How the mean speed varies with height.
///
/// Spelled snake_case on the wire, because a scene is JSON and every other
/// field in it is snake_case; the PascalCase spelling is still accepted so a
/// hand-written config does not break. `Power` is the default because it is the
/// one with no extra parameter to get wrong: a `Log` law silently means nothing
/// without a roughness length, and `None` means a wind that does not slow down
/// near the ground, which is not what a boundary layer does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShearLaw {
    /// The default: a power-law boundary layer, `U(z) = U_ref (z/z_ref)^a`.
    #[default]
    #[serde(alias = "Power")]
    Power,
    #[serde(alias = "Log")]
    Log,
    #[serde(alias = "None")]
    None,
}

/// Which gust spectrum the frozen field is generated from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Spectrum {
    /// The default: Dryden, whose scale length is the one MIL-F-8785C states.
    #[default]
    #[serde(alias = "Dryden")]
    Dryden,
    #[serde(alias = "VonKarman")]
    VonKarman,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindConfig {
    /// Mean wind speed at reference height [m/s].
    pub mean_speed_m_s: f64,
    /// Reference height of `mean_speed_m_s` [m].
    pub reference_height_m: f64,
    /// Power-law exponent (open country ~0.14, urban ~0.33).
    pub power_exponent: f64,
    /// Roughness length for the log law [m].
    pub roughness_m: f64,
    pub shear: ShearLaw,
    /// Turbulence intensity at reference height (sigma_u / U_ref).
    pub turbulence_intensity: f64,
    /// Component sigmas as fractions of sigma_u (u=1, v, w).
    pub sigma_v_frac: f64,
    pub sigma_w_frac: f64,
    /// Integral length scale [m].
    pub length_scale_m: f64,
    /// Advection / forward speed used to convert length to time [m/s].
    pub advection_m_s: f64,
    pub spectrum: Spectrum,
    pub seed: u64,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            mean_speed_m_s: 10.0,
            reference_height_m: 10.0,
            power_exponent: 0.14,
            roughness_m: 0.03,
            shear: ShearLaw::Power,
            turbulence_intensity: 0.12,
            sigma_v_frac: 0.8,
            sigma_w_frac: 0.5,
            length_scale_m: 100.0,
            advection_m_s: 10.0,
            spectrum: Spectrum::Dryden,
            seed: 0,
        }
    }
}

/// Smallest mean wind the turbulence scale is derived from [m/s].
///
/// `sigma_u = TI * U(z)`, so a zero mean would give a zero gust. Below this mean
/// the local turbulence stays at `TI * 0.5` rather than vanishing, because a
/// real surface layer is *more* turbulent near the ground, not less. The
/// substitution is explicit here and named, rather than hidden in a bare
/// `.max(0.5)`.
pub const SIGMA_SCALE_MIN_MEAN_M_S: f64 = 0.5;

/// Log-law heights are evaluated at `z >= z0 * this`, because `ln(z / z0)` is
/// negative below the roughness length and undefined at it.
const LOG_LAW_Z_OVER_Z0: f64 = 1.01;

impl WindConfig {
    /// Mean wind speed at height `z_m` [m/s].
    ///
    /// Non-finite heights and heights below ground are not answered with a
    /// plausible number: a `NaN` previously became the floor, because
    /// `f64::max` returns the *other* operand when one side is `NaN`, so a
    /// mistyped height reported a normal wind speed. `NaN` in returns `NaN`
    /// out, which is visible in the result instead of hidden.
    pub fn mean_speed_at(&self, z_m: f64) -> f64 {
        if !z_m.is_finite() {
            return f64::NAN;
        }
        match self.shear {
            ShearLaw::None => self.mean_speed_m_s,
            ShearLaw::Power => {
                // `(z / zh)^alpha` is exactly 0 at the ground and finite there,
                // so this branch needs no floor. The old `z.max(0.1)` reported
                // 52% of the reference speed at `z = 0` (5.2 m/s for a 10 m/s
                // reference at 10 m), which a landing vehicle would have taken
                // as real wind. At or below the datum the power law's own value
                // is 0, so that is returned as the ground-level answer rather
                // than a negative height raised to a fractional power (which is
                // `NaN`).
                if z_m <= 0.0 {
                    return 0.0;
                }
                let zh = self.reference_height_m;
                self.mean_speed_m_s * (z_m / zh).powf(self.power_exponent)
            }
            ShearLaw::Log => {
                // `roughness_m` is validated positive in `WindField::new`, so no
                // clamp here: the old `.clamp(1e-4, 10.0)` silently changed a
                // declared surface roughness.
                let z0 = self.roughness_m;
                let z = z_m.max(z0 * LOG_LAW_Z_OVER_Z0);
                let href = self.reference_height_m.max(z0 * LOG_LAW_Z_OVER_Z0);
                self.mean_speed_m_s * (z / z0).ln() / (href / z0).ln()
            }
        }
    }

    /// Standard deviation of the three fluctuating components at height `z_m`.
    /// Checks the fields the shear laws divide by or take a logarithm of.
    ///
    /// `WindField::new` runs this before it builds the gust filters, so a bad
    /// config is refused once with a named field instead of being clamped inside
    /// every sample. `roughness_m` used to be `.clamp(1e-4, 10.0)` and
    /// `reference_height_m` was used unvalidated (`(z / zh).powf(alpha)` with
    /// `zh = 0` is `inf`).
    pub fn validate(&self) -> Result<(), WindError> {
        if !self.mean_speed_m_s.is_finite() || self.mean_speed_m_s < 0.0 {
            return Err(WindError::BadConfig {
                field: "mean_speed_m_s",
                value: self.mean_speed_m_s,
                reason: "finite and non-negative (a negative mean wind is not a wind)",
            });
        }
        if !self.reference_height_m.is_finite() || self.reference_height_m <= 0.0 {
            return Err(WindError::BadConfig {
                field: "reference_height_m",
                value: self.reference_height_m,
                reason: "finite and positive (the power and log laws divide by the reference height)",
            });
        }
        if !self.power_exponent.is_finite() || self.power_exponent <= 0.0 {
            return Err(WindError::BadConfig {
                field: "power_exponent",
                value: self.power_exponent,
                reason: "finite and positive (a zero exponent has no shear)",
            });
        }
        if !self.roughness_m.is_finite() || self.roughness_m <= 0.0 {
            return Err(WindError::BadConfig {
                field: "roughness_m",
                value: self.roughness_m,
                reason: "finite and positive (the log law takes ln(z / z0))",
            });
        }
        if !self.advection_m_s.is_finite() || self.advection_m_s <= 0.0 {
            return Err(WindError::BadAdvection {
                advection_m_s: self.advection_m_s,
            });
        }
        if !self.turbulence_intensity.is_finite() || self.turbulence_intensity < 0.0 {
            return Err(WindError::BadConfig {
                field: "turbulence_intensity",
                value: self.turbulence_intensity,
                reason: "finite and non-negative",
            });
        }
        if !self.length_scale_m.is_finite() || self.length_scale_m <= 0.0 {
            return Err(WindError::BadConfig {
                field: "length_scale_m",
                value: self.length_scale_m,
                reason: "finite and positive (the Dryden filter needs a length scale)",
            });
        }
        Ok(())
    }

    pub fn sigma_at(&self, z_m: f64) -> [f64; 3] {
        // Local turbulence scales with the local mean (shear production), held
        // at a named floor so the field does not vanish at the surface.
        let mean = if z_m.is_finite() {
            self.mean_speed_at(z_m).max(SIGMA_SCALE_MIN_MEAN_M_S)
        } else {
            // No height, no standard deviation. Returning the floor here would
            // report calm-air turbulence for a mistyped query.
            return [f64::NAN; 3];
        };
        let su = self.turbulence_intensity * mean;
        [su, su * self.sigma_v_frac, su * self.sigma_w_frac]
    }
}

/// Seeded xorshift64* Gaussian source (same stream as `gust.rs`).
struct GaussStream {
    state: u64,
    spare: Option<f64>,
}

impl GaussStream {
    /// Smallest uniform sample Box-Muller may take.
    ///
    /// `ln(0)` is `-inf`, so the transform needs a strictly positive argument.
    /// The generator is a 53-bit integer divided by `2^53`, so zero has
    /// probability `2^-53` per draw; this bound truncates the standard-normal
    /// tail at `sqrt(-2 ln 1e-12) = 7.43` sigma, far outside anything a
    /// turbulence filter is asked to carry. A *numerical guard*, not a physical
    /// cut-off -- the same constant and the same reason as
    /// `blackbird_solvers::gust::DrydenGustFilter::BOX_MULLER_U1_MIN`.
    const BOX_MULLER_U1_MIN: f64 = 1.0e-12;

    fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9e37_79b9_7f4a_7c15 | 1, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    fn next(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
            .max(Self::BOX_MULLER_U1_MIN);
        let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

/// One shaped component filter state.
#[derive(Clone, Copy)]
struct Component {
    state1: f64,
    state2: f64,
    sigma: f64,
}

#[derive(Debug, thiserror::Error, Clone, PartialEq)]
pub enum WindError {
    #[error(
        "a wind sample step must be finite and non-negative, got dt_s = {dt_s} s; \
         a negative step would run the gust backwards in time"
    )]
    BadTimeStep { dt_s: f64 },
    #[error(
        "WindConfig.advection_m_s must be finite and positive, got {advection_m_s} m/s; \
         it is the Taylor-hypothesis speed that turns the gust length scale into a \
         time scale, so it cannot be zero"
    )]
    BadAdvection { advection_m_s: f64 },
    #[error(
        "a wind sample height must be finite, got z_m = {z_m} m; an infinite or NaN \
         height has no mean speed and no turbulence scale, so the sample would be NaN"
    )]
    BadSampleHeight { z_m: f64 },
    #[error("WindConfig field `{field}` must be {reason}, got {value}")]
    BadConfig {
        field: &'static str,
        value: f64,
        reason: &'static str,
    },
}

pub struct WindField {
    cfg: WindConfig,
    rng: GaussStream,
    comps: [Component; 3],
    /// Last shaped fluctuation per component, at `last_z`.
    last_out: [f64; 3],
    /// Last queried height (filters re-scaled when the query height changes).
    last_z: f64,
    t: f64,
}

impl WindField {
    /// Builds the field, refusing an unusable config.
    ///
    /// `WindConfig` is a public struct with no constructor, so this is where the
    /// shear-law denominators are checked once. Building a field from a zero
    /// roughness or a zero reference height used to succeed and then produce
    /// `inf`/`NaN` from the first sample.
    pub fn new(cfg: WindConfig) -> Result<Self, WindError> {
        cfg.validate()?;
        let sig = cfg.sigma_at(cfg.reference_height_m);
        let last_z = cfg.reference_height_m;
        let seed = cfg.seed;
        Ok(Self {
            cfg,
            rng: GaussStream::new(seed),
            comps: [
                Component { state1: 0.0, state2: 0.0, sigma: sig[0] },
                Component { state1: 0.0, state2: 0.0, sigma: sig[1] },
                Component { state1: 0.0, state2: 0.0, sigma: sig[2] },
            ],
            last_out: [0.0; 3],
            last_z,
            t: 0.0,
        })
    }

    pub fn config(&self) -> &WindConfig {
        &self.cfg
    }

    pub fn time(&self) -> f64 {
        self.t
    }

    fn step_component(c: &mut Component, eta: f64, dt: f64, tau: f64, spectrum: Spectrum) -> f64 {
        match spectrum {
            Spectrum::Dryden => {
                let a = (-dt / tau).exp();
                let b = c.sigma * (1.0 - a * a).sqrt();
                c.state1 = a * c.state1 + b * eta;
                c.state2 = c.state1;
                c.state1
            }
            Spectrum::VonKarman => {
                // Two cascaded first-order sections, each variance
                // preserving for unit input: s1 = a s1 + b eta,
                // s2 = a s2 + b s1 with b = sqrt(1-a^2). The cascade
                // output variance is (1+a^2)/(1-a^2) * sigma^2 (sum of
                // (k+1)^2 a^{2k} = (1+a^2)/(1-a^2)^3), so we scale by
                // sqrt((1-a^2)/(1+a^2)) to land exactly on sigma.
                let a = (-dt / tau).exp();
                let b = (1.0 - a * a).sqrt();
                c.state1 = a * c.state1 + b * eta;
                c.state2 = a * c.state2 + b * c.state1;
                c.state2 * c.sigma * ((1.0 - a * a) / (1.0 + a * a)).sqrt()
            }
        }
    }

    /// Advance the field by `dt_s` and sample at height `z_m`.
    /// Returns [u (mean+fluctuation along wind), v, w] in m/s (wind blows
    /// toward +x at the reference direction).
    ///
    /// `dt_s` is used as given. It used to be floored at `1e-6 s`, with two
    /// consequences: a `1e-7 s` structural step advanced the gust **ten times too
    /// fast** (the filter saw `1e-6`), and a repeated sample of the *same* instant
    /// (`dt = 0`, two systems sharing one gust) drew a fresh random number and
    /// moved the state on, so the "same" gust differed between callers. A zero
    /// step now means "this instant" and is deterministic; a negative or non-finite
    /// step is refused.
    ///
    /// The Taylor time scale `length_scale / advection` is used as given too. The
    /// old `advection_m_s.max(0.1)` silently shortened the gust correlation time for
    /// any advection below 0.1 m/s instead of saying the config was unusable.
    pub fn sample(&mut self, z_m: f64, dt_s: f64) -> Result<[f64; 3], WindError> {
        if !(dt_s.is_finite() && dt_s >= 0.0) {
            return Err(WindError::BadTimeStep { dt_s });
        }
        // The height decides both the mean (shear law) and the fluctuation scale.
        // A non-finite one made `sigma_at` answer NaN, which was then written to
        // `last_out` and handed back as an `Ok` sample -- a NaN gust that every
        // later `sample_frozen` call repeated. A finite height below the ground
        // plane is not refused: the shear law gives it zero mean speed and the
        // named sigma floor, which is a defined answer.
        if !z_m.is_finite() {
            return Err(WindError::BadSampleHeight { z_m });
        }
        let advection = self.cfg.advection_m_s;
        if !(advection.is_finite() && advection > 0.0) {
            return Err(WindError::BadAdvection {
                advection_m_s: advection,
            });
        }
        let dt = dt_s;
        let tau = (self.cfg.length_scale_m / advection).max(dt);
        let target_sigma = self.cfg.sigma_at(z_m);
        let mut out = [0.0; 3];
        for i in 0..3 {
            let eta = self.rng.next();
            // Re-scale filter sigma to the local height sigma (shear).
            self.comps[i].sigma = target_sigma[i];
            let v = Self::step_component(&mut self.comps[i], eta, dt, tau, self.cfg.spectrum);
            out[i] = v;
        }
        self.last_out = out;
        self.last_z = z_m;
        self.t += dt;
        let mean = self.cfg.mean_speed_at(z_m);
        Ok([mean + out[0], out[1], out[2]])
    }

    /// Simulated time the field has been advanced through [s].
    ///
    /// A `dt = 0` sample does not move it, which is what makes a repeated sample of
    /// one instant reproducible.
    pub fn elapsed_s(&self) -> f64 {
        self.t
    }

    /// Sample without advancing time (for spatial queries of the mean profile
    /// plus the current fluctuation state).
    ///
    /// The stored fluctuation was produced for `last_z`; asking for another
    /// height rescales it by the ratio of local sigmas (the same shear scaling
    /// the filter uses). Nothing is clamped: a stored gust keeps its value.
    pub fn sample_frozen(&self, z_m: f64) -> [f64; 3] {
        let mean = self.cfg.mean_speed_at(z_m);
        let scale = self.cfg.sigma_at(z_m);
        let ref_sigma = self.cfg.sigma_at(self.last_z);
        let mut out = [mean, 0.0, 0.0];
        for i in 0..3 {
            // A zero reference sigma means the stored fluctuation is exactly zero,
            // because the filter was driven with `b = sigma = 0` when it was taken;
            // there is nothing to rescale. The old `.max(1e-12)` reached the same
            // number by dividing 0 by a floor, which would have scaled a *non-zero*
            // stored gust by 1e12 if one had ever coexisted with a zero sigma.
            let ratio = if ref_sigma[i] > 0.0 {
                scale[i] / ref_sigma[i]
            } else {
                0.0
            };
            out[i] += self.last_out[i] * ratio;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(series: &[f64]) -> f64 {
        let m = series.iter().sum::<f64>() / series.len() as f64;
        (series.iter().map(|v| (v - m).powi(2)).sum::<f64>() / series.len() as f64).sqrt()
    }

    #[test]
    fn dryden_component_sigmas_match_input() {
        let cfg = WindConfig {
            mean_speed_m_s: 12.0,
            reference_height_m: 10.0,
            turbulence_intensity: 0.15,
            length_scale_m: 80.0,
            advection_m_s: 12.0,
            seed: 7,
            ..Default::default()
        };
        let mut wf = WindField::new(cfg.clone()).expect("valid wind config");
        let n = 120_000;
        let mut us = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        for _ in 0..n {
            let s = wf.sample(10.0, 0.02).unwrap();
            us.push(s[0]);
            vs.push(s[1]);
            ws.push(s[2]);
        }
        let sig = cfg.sigma_at(10.0);
        for (name, v, s) in [("u", rms(&us), sig[0]), ("v", rms(&vs), sig[1]), ("w", rms(&ws), sig[2])] {
            let e = (v - s).abs() / s;
            assert!(e < 0.06, "{name}: rms {v:.3} vs sigma {s:.3} ({e:.3})");
        }
    }

    /// The ground is a real height, and a mistyped height is not a normal wind.
    ///
    /// `mean_speed_at` used `z.max(0.1)`, so a query at the ground reported 52%
    /// of the reference speed (5.2 m/s for a 10 m/s reference at 10 m, power
    /// exponent 0.14) and a landing vehicle would have solved against wind that
    /// is not there. The power law is 0 at `z = 0` and finite, so it needs no
    /// floor. A `NaN` height was worse: `f64::max` returns the other operand when
    /// one is `NaN`, so `NaN` silently became the floor.
    /// The sampler floored its own step at `1e-6 s`. A `1e-7 s` structural step was
    /// therefore integrated ten times too fast, and a repeated sample of one instant
    /// drew a new random number and moved the filter on, so two callers reading the
    /// "same" gust disagreed.
    #[test]
    fn a_wind_step_is_honoured_exactly_and_a_repeated_instant_is_the_same_gust() {
        let cfg = WindConfig::default();
        let mut wf = WindField::new(cfg.clone()).expect("valid wind config");
        let again = wf.sample(10.0, 0.0).unwrap();
        let once_more = wf.sample(10.0, 0.0).unwrap();
        assert_eq!(again, once_more, "dt = 0 must be this instant, not a new step");
        assert_eq!(wf.elapsed_s(), 0.0, "dt = 0 must not advance the clock");

        // A nanosecond-scale step advances the clock by exactly that, not by 1e-6.
        let mut wf = WindField::new(cfg).expect("valid wind config");
        for _ in 0..10 {
            wf.sample(10.0, 1.0e-7).unwrap();
        }
        assert!(
            (wf.elapsed_s() - 1.0e-6).abs() < 1.0e-15,
            "ten 100 ns steps must be 1 us, got {}",
            wf.elapsed_s()
        );
    }

    /// A negative or non-finite step used to be raised to `1e-6 s`, which ran the
    /// gust forward for a caller asking for the past. The Taylor speed had the same
    /// treatment at `0.1 m/s`.
    #[test]
    fn a_wind_step_or_advection_that_is_not_physical_is_refused() {
        let mut wf = WindField::new(WindConfig::default()).expect("valid wind config");
        for bad in [-1.0e-3, f64::NAN, f64::INFINITY] {
            let err = wf.sample(10.0, bad).expect_err("a bad step must be refused");
            assert!(err.to_string().contains("dt_s"), "{err}");
        }
        assert_eq!(wf.elapsed_s(), 0.0, "a refused sample must not advance the clock");

        // Zero advection is now refused where the field is built, not on the
        // first sample: the config cannot produce a gust time scale at all.
        let err = WindField::new(WindConfig {
            advection_m_s: 0.0,
            ..WindConfig::default()
        })
        .err()
        .expect("zero advection must be refused at construction");
        assert!(err.to_string().contains("advection_m_s"), "{err}");

        // A slow but real advection is used as given: no silent 0.1 m/s floor.
        let mut wf = WindField::new(WindConfig {
            advection_m_s: 0.05,
            ..WindConfig::default()
        }).expect("valid wind config");
        let mut wf_fast = WindField::new(WindConfig {
            advection_m_s: 0.1,
            ..WindConfig::default()
        }).expect("valid wind config");
        // The gust correlation time differs by 2x, so the same seed gives a different
        // trace; the point of the gate is that the 0.05 m/s config is not silently
        // replaced by the 0.1 m/s one.
        let a: Vec<f64> = (0..20).map(|_| wf.sample(10.0, 0.02).unwrap()[0]).collect();
        let b: Vec<f64> = (0..20).map(|_| wf_fast.sample(10.0, 0.02).unwrap()[0]).collect();
        assert_ne!(a, b, "advection must reach the time scale");
        assert!(a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn the_ground_has_no_wind_and_a_nan_height_is_not_a_wind_speed() {
        let p = WindConfig {
            mean_speed_m_s: 10.0,
            reference_height_m: 10.0,
            power_exponent: 0.14,
            shear: ShearLaw::Power,
            ..Default::default()
        };
        assert_eq!(p.mean_speed_at(0.0), 0.0, "the power law is 0 at the ground");
        assert!(p.mean_speed_at(1.0) > 0.0 && p.mean_speed_at(1.0) < 10.0);
        // Monotone in height, which the floor broke below 0.1 m.
        let mut last = 0.0;
        for z in [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 10.0, 100.0] {
            let v = p.mean_speed_at(z);
            assert!(v >= last, "speed at {z} m ({v}) is below the speed at the height below");
            last = v;
        }
        // Below ground there is no wind to report, and no NaN either.
        assert_eq!(p.mean_speed_at(-5.0), 0.0);

        // A non-finite height propagates instead of answering with the floor.
        assert!(p.mean_speed_at(f64::NAN).is_nan(), "NaN height must not be a wind speed");
        assert!(p.mean_speed_at(f64::INFINITY).is_nan());
        assert!(p.sigma_at(f64::NAN).iter().all(|v| v.is_nan()));

        // The log law still needs `z > z0`: it is evaluated just above the
        // roughness and stays positive and finite.
        let l = WindConfig {
            mean_speed_m_s: 8.0,
            reference_height_m: 10.0,
            roughness_m: 0.1,
            shear: ShearLaw::Log,
            ..Default::default()
        };
        let near = l.mean_speed_at(0.0);
        assert!(near.is_finite() && near > 0.0, "log law at the surface: {near}");
        assert!(near < l.mean_speed_at(1.0));

        // The turbulence floor is named, not bare, and is the documented value.
        let sig = p.sigma_at(0.0);
        assert!(
            (sig[0] - p.turbulence_intensity * SIGMA_SCALE_MIN_MEAN_M_S).abs() < 1e-12,
            "surface sigma {} is not TI * {}",
            sig[0],
            SIGMA_SCALE_MIN_MEAN_M_S
        );
    }

    /// Calm air is a configuration, not a division: zero turbulence intensity
    /// must sample a steady wind and freeze to a finite fluctuation.
    #[test]
    fn a_zero_turbulence_intensity_samples_calm_air_and_freezes_finite() {
        let cfg = WindConfig { turbulence_intensity: 0.0, mean_speed_m_s: 7.0, ..Default::default() };
        let mut wf = WindField::new(cfg).expect("calm air is a valid config");
        for _ in 0..20 {
            let s = wf.sample(10.0, 0.02).expect("finite height");
            assert_eq!(s, [7.0, 0.0, 0.0], "calm air must have no fluctuation");
            let f = wf.sample_frozen(10.0);
            assert!(f.iter().all(|v| v.is_finite()), "frozen sample {f:?}");
            assert_eq!(f[0], 7.0);
        }
    }

    /// A height the model cannot evaluate is refused, never returned as a NaN gust.
    #[test]
    fn a_non_finite_sample_height_is_refused() {
        let cfg = WindConfig::default();
        let mut wf = WindField::new(cfg).expect("valid wind config");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = wf.sample(bad, 0.01).expect_err("a non-finite height must be refused");
            assert!(matches!(err, WindError::BadSampleHeight { z_m } if z_m.is_nan() || z_m.is_infinite()));
        }
        // The field is still usable afterwards: the refused call drew no random
        // number and advanced no state.
        let before = wf.time();
        let s = wf.sample(10.0, 0.0).expect("finite height");
        assert!(s.iter().all(|v| v.is_finite()), "{s:?}");
        assert_eq!(wf.time(), before);
    }

    #[test]
    fn same_seed_same_field() {
        let cfg = WindConfig { seed: 99, ..Default::default() };
        let mut a = WindField::new(cfg.clone()).expect("valid wind config");
        let mut b = WindField::new(cfg).expect("valid wind config");
        for _ in 0..1000 {
            assert_eq!(a.sample(15.0, 0.03).unwrap(), b.sample(15.0, 0.03).unwrap());
        }
    }

    #[test]
    fn shear_power_and_log_laws() {
        let p = WindConfig { mean_speed_m_s: 8.0, reference_height_m: 10.0, power_exponent: 0.2, shear: ShearLaw::Power, ..Default::default() };
        assert!((p.mean_speed_at(10.0) - 8.0).abs() < 1e-12);
        let at20 = p.mean_speed_at(20.0);
        assert!((at20 - 8.0 * 2.0_f64.powf(0.2)).abs() < 1e-9, "{at20}");
        let l = WindConfig { mean_speed_m_s: 8.0, reference_height_m: 10.0, roughness_m: 0.1, shear: ShearLaw::Log, ..Default::default() };
        assert!((l.mean_speed_at(10.0) - 8.0).abs() < 1e-9);
        assert!(l.mean_speed_at(100.0) > l.mean_speed_at(10.0));
        assert!(l.mean_speed_at(1.0) > 0.0 && l.mean_speed_at(1.0) < 8.0);
    }

    #[test]
    fn vonkarman_sigmas_match_input() {
        let cfg = WindConfig {
            mean_speed_m_s: 10.0,
            reference_height_m: 10.0,
            turbulence_intensity: 0.12,
            length_scale_m: 120.0,
            advection_m_s: 10.0,
            spectrum: Spectrum::VonKarman,
            seed: 3,
            ..Default::default()
        };
        let mut wf = WindField::new(cfg.clone()).expect("valid wind config");
        let n = 120_000;
        let mut us = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        for _ in 0..n {
            let s = wf.sample(10.0, 0.02).unwrap();
            us.push(s[0]);
            vs.push(s[1]);
            ws.push(s[2]);
        }
        let sig = cfg.sigma_at(10.0);
        // 15% tolerance: the double filter's output is correlated over
        // ~2*tau, so the effective sample count is ~25x smaller than
        // the Dryden first-order case at the same record length.
        for (name, v, s) in [("u", rms(&us), sig[0]), ("v", rms(&vs), sig[1]), ("w", rms(&ws), sig[2])] {
            let e = (v - s).abs() / s;
            assert!(e < 0.15, "{name}: rms {v:.3} vs sigma {s:.3} ({e:.3})");
        }
    }

    #[test]
    fn frozen_sample_matches_the_last_sampled_fluctuation() {
        // Both spectra: `sample_frozen` at the same height must return exactly
        // what `sample` just produced (no first-stage state, no 3-sigma clamp).
        for spectrum in [Spectrum::Dryden, Spectrum::VonKarman] {
            let cfg = WindConfig { seed: 11, spectrum, ..Default::default() };
            let mut wf = WindField::new(cfg).expect("valid wind config");
            for _ in 0..50 {
                let live = wf.sample(15.0, 0.02).unwrap();
                let frozen = wf.sample_frozen(15.0);
                for i in 0..3 {
                    assert!(
                        (live[i] - frozen[i]).abs() < 1e-12,
                        "{spectrum:?} comp {i}: live {live:?} frozen {frozen:?}"
                    );
                }
            }
            // At another height the fluctuation scales with the local sigma ratio.
            let at_15 = wf.sample_frozen(15.0);
            let at_30 = wf.sample_frozen(30.0);
            let sig15 = wf.config().sigma_at(15.0);
            let sig30 = wf.config().sigma_at(30.0);
            for i in 0..3 {
                let expected = at_15[i] - wf.config().mean_speed_at(15.0);
                let got = at_30[i] - wf.config().mean_speed_at(30.0);
                if i == 0 {
                    assert!((got - expected * sig30[0] / sig15[0]).abs() < 1e-12);
                } else {
                    assert!((got - expected * sig30[i] / sig15[i]).abs() < 1e-12);
                }
            }
        }
    }
}
