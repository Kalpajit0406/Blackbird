//! Phase L5: Slow-rate incremental crack growth (Paris law), cycle-resolved
//! Palmgren-Miner fatigue damage accumulation, and POD Reduced-Order Model
//! (ROM) preview with convex-hull verification guard.

use std::time::Instant;

use faer::Mat;

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, NamedMonitor,
    ParameterUpdate, StepOutput,
};

/// Upper bound on `a / W` for the Feddersen finite-width correction
/// `Y = sqrt(sec(pi a / 2W))`. Past it the secant turns over and the factor
/// blows up (and the LEFM small-scale-yielding assumption fails). The correction
/// is evaluated at this bound and `step()` refuses to advance a crack beyond it,
/// so the clamp is never a silent answer that looks physical.
pub const MAX_HALF_WIDTH_RATIO: f64 = 0.92;

/// Live slow-rate incremental Paris crack-growth stepper:
/// `solve K_I(a) -> da = C * (Delta_K)^m * dN -> advance a -> re-solve`.
pub struct ParisCrackStepper {    pub a_m: f64,
    pub half_width_m: f64,
    pub delta_sigma_pa: f64,
    pub paris_c: f64,
    pub paris_m: f64,
    pub k_ic_pa_sqrt_m: f64,
    pub cycles_per_step: f64,
    pub total_cycles: f64,
    pub fractured: bool,
    pub dt_s: f64,
    pub sim_time_s: f64,
    pub step_index: usize,
    pub bc_log: Vec<BcChangeEvent>,
}

impl ParisCrackStepper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        a0_m: f64,
        half_width_m: f64,
        delta_sigma_pa: f64,
        paris_c: f64,
        paris_m: f64,
        k_ic_pa_sqrt_m: f64,
        cycles_per_step: f64,
        dt_s: f64,
    ) -> Self {
        Self {
            a_m: a0_m,
            half_width_m,
            delta_sigma_pa,
            paris_c,
            paris_m,
            k_ic_pa_sqrt_m,
            cycles_per_step,
            total_cycles: 0.0,
            fractured: false,
            dt_s,
            sim_time_s: 0.0,
            step_index: 0,
            bc_log: Vec::new(),
        }
    }

    /// Analytic center-crack stress intensity factor `Delta_K = Y * Delta_sigma * sqrt(pi * a)`
    /// with finite-width Feddersen correction `Y = 1.0` when `half_width_m` is infinite or
    /// `sqrt(sec(pi * a / (2 W)))` otherwise.
    pub fn current_delta_k(&self) -> f64 {
        let y = if self.half_width_m.is_finite() {
            let ratio = (self.a_m / self.half_width_m).clamp(0.0, MAX_HALF_WIDTH_RATIO);
            (1.0 / (std::f64::consts::FRAC_PI_2 * ratio).cos()).sqrt()
        } else {
            1.0
        };
        y * self.delta_sigma_pa * (std::f64::consts::PI * self.a_m).sqrt()
    }

    /// `a / W`, or 0 for an infinite-width plate.
    pub fn half_width_ratio(&self) -> f64 {
        if self.half_width_m.is_finite() {
            self.a_m / self.half_width_m
        } else {
            0.0
        }
    }
}

impl LiveStepper for ParisCrackStepper {
    fn name(&self) -> &str {
        "paris_crack_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live (slow-rate crack) — Paris da/dN (m={:.2}, dN={:.0}/step), reduced fidelity — reportable numbers come from batch run",
            self.paris_m, self.cycles_per_step
        )
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        if self.half_width_ratio() > MAX_HALF_WIDTH_RATIO {
            return Err(LiveError::Solver(format!(
                "crack half-length a = {:.6e} m reaches a/W = {:.3} > {MAX_HALF_WIDTH_RATIO}: \
                 the Feddersen finite-width K_I correction is out of range here",
                self.a_m,
                self.half_width_ratio()
            )));
        }
        let dk = self.current_delta_k();
        if !self.fractured {
            if dk >= self.k_ic_pa_sqrt_m {
                self.fractured = true;
            } else {
                // Midpoint integration over `cycles_per_step`
                let da_dn_0 = self.paris_c * (dk / 1.0e6).powf(self.paris_m);
                let a_mid = self.a_m + 0.5 * da_dn_0 * self.cycles_per_step;
                let dk_mid = {
                    let save = self.a_m;
                    self.a_m = a_mid;
                    let k = self.current_delta_k();
                    self.a_m = save;
                    k
                };
                let da_dn_mid = self.paris_c * (dk_mid / 1.0e6).powf(self.paris_m);
                self.a_m += da_dn_mid * self.cycles_per_step;
                self.total_cycles += self.cycles_per_step;
                if self.current_delta_k() >= self.k_ic_pa_sqrt_m {
                    self.fractured = true;
                }
            }
        }
        let dk_after = self.current_delta_k();
        self.step_index += 1;
        self.sim_time_s += self.dt_s;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors: MonitorSample {
                step_index: self.step_index,
                sim_time_s: self.sim_time_s,
                primary_metric: self.a_m,
                secondary_metric: dk_after / 1.0e6,
                residual_or_error: 0.0,
                mass_or_energy: self.total_cycles,
                aux_metric: Some(NamedMonitor {
                    name: "fractured_flag".to_string(),
                    value: if self.fractured { 1.0 } else { 0.0 },
                }),
                wall_time_ms: wall_ms,
            },
            field: LiveFieldSnapshot::ScalarTrace {
                label: "crack half-length a (m) / delta_K (MPa*sqrt(m))".to_string(),
                primary: self.a_m,
                secondary: dk_after / 1.0e6,
            },
        })
    }

    fn apply_parameter_update(&mut self, upd: &ParameterUpdate) -> Result<Vec<BcChangeEvent>, LiveError> {
        if let ParameterUpdate::TipLoad(new_ds_pa) = *upd {
            let old = self.delta_sigma_pa;
            self.delta_sigma_pa = new_ds_pa.abs().max(1.0);
            return Ok(vec![BcChangeEvent {
                sim_time_s: self.sim_time_s,
                parameter: "delta_sigma_pa".to_string(),
                old_value: old,
                new_value: self.delta_sigma_pa,
            }]);
        }
        Ok(Vec::new())
    }
}

/// Live cycle-resolved Palmgren-Miner cumulative fatigue damage stepper.
pub struct MinerFatigueStepper {
    pub stress_amp_pa: f64,
    pub sn_sigma_ref_pa: f64,
    pub sn_n_ref: f64,
    pub basquin_b: f64,
    pub cycles_per_step: f64,
    pub damage: f64,
    pub total_cycles: f64,
    pub dt_s: f64,
    pub sim_time_s: f64,
    pub step_index: usize,
}

impl MinerFatigueStepper {
    pub fn new(
        stress_amp_pa: f64,
        sn_sigma_ref_pa: f64,
        sn_n_ref: f64,
        basquin_b: f64,
        cycles_per_step: f64,
        dt_s: f64,
    ) -> Self {
        Self {
            stress_amp_pa,
            sn_sigma_ref_pa,
            sn_n_ref,
            basquin_b,
            cycles_per_step,
            damage: 0.0,
            total_cycles: 0.0,
            dt_s,
            sim_time_s: 0.0,
            step_index: 0,
        }
    }

    /// Basquin cycles to failure at a stress amplitude.
    ///
    /// There is deliberately **no** floor on the stress ratio. The old
    /// `.max(1e-6)` turned a part that is not being cycled at all into a finite
    /// life of `n_ref * 1e6^b` (about 1e27 cycles at `b = 4.5`), which is a
    /// number, and `step` then accumulated a real damage fraction against it.
    /// Zero amplitude is an infinite life: `ratio.powf(-b)` is `+inf` for a zero
    /// base and `step` adds exactly zero damage, which is the correct answer.
    /// A negative amplitude is not a physical amplitude at all, so it is
    /// reported as infinite life rather than raised to a fractional power and
    /// returned as `NaN` (`(-x)^-4.5` is `NaN`, and a `NaN` damage would poison
    /// every later step).
    ///
    /// The infinite value propagates: `secondary_metric` in the monitor sample
    /// carries `nf`, and `serde_json` writes a non-finite float as `null`, which
    /// a consumer reads as "no finite life at this amplitude".
    pub fn cycles_to_failure(&self, stress_pa: f64) -> f64 {
        if !stress_pa.is_finite() || stress_pa <= 0.0 {
            return f64::INFINITY;
        }
        let ratio = stress_pa / self.sn_sigma_ref_pa;
        self.sn_n_ref * ratio.powf(-self.basquin_b)
    }
}

impl LiveStepper for MinerFatigueStepper {
    fn name(&self) -> &str {
        "miner_fatigue_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live (cycle-resolved fatigue) — Palmgren-Miner (dN={:.0}/step), reduced fidelity — reportable numbers come from batch run",
            self.cycles_per_step
        )
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        let nf = self.cycles_to_failure(self.stress_amp_pa);
        self.damage += self.cycles_per_step / nf;
        self.total_cycles += self.cycles_per_step;
        self.step_index += 1;
        self.sim_time_s += self.dt_s;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors: MonitorSample {
                step_index: self.step_index,
                sim_time_s: self.sim_time_s,
                primary_metric: self.damage,
                secondary_metric: nf,
                residual_or_error: 0.0,
                mass_or_energy: self.total_cycles,
                aux_metric: Some(NamedMonitor {
                    name: "failed_flag".to_string(),
                    value: if self.damage >= 1.0 { 1.0 } else { 0.0 },
                }),
                wall_time_ms: wall_ms,
            },
            field: LiveFieldSnapshot::ScalarTrace {
                label: "Miner damage / cycles to failure".to_string(),
                primary: self.damage,
                secondary: nf,
            },
        })
    }

    fn apply_parameter_update(&mut self, upd: &ParameterUpdate) -> Result<Vec<BcChangeEvent>, LiveError> {
        if let ParameterUpdate::TipLoad(new_s_pa) = *upd {
            // `abs()` keeps the magnitude, which is what a fatigue amplitude is.
            // The old `.max(1.0)` also turned a caller's 0 Pa (a part held at a
            // steady load, so no cycles at all) into 1 Pa, and the stepper then
            // reported fatigue damage the user never asked for. A zero magnitude
            // is a legitimate steady state: it now yields infinite life and zero
            // damage. Only a non-finite amplitude is refused.
            if !new_s_pa.is_finite() {
                return Err(LiveError::UnsupportedParameter(format!(
                    "stress_amp_pa = {new_s_pa} is not a finite amplitude; pass a real stress \
                     in Pa (0 Pa means unloaded, which is an infinite life)"
                )));
            }
            let old = self.stress_amp_pa;
            self.stress_amp_pa = new_s_pa.abs();
            return Ok(vec![BcChangeEvent {
                sim_time_s: self.sim_time_s,
                parameter: "stress_amp_pa".to_string(),
                old_value: old,
                new_value: self.stress_amp_pa,
            }]);
        }
        Ok(Vec::new())
    }
}

/// POD Reduced-Order Model (ROM) preview with strict convex-hull guard.
#[derive(Debug, Clone)]
pub struct RomEvaluation {
    pub field: Vec<f64>,
    pub verified: bool,
    pub label: String,
}

pub struct PodRomPreview {
    params: Vec<f64>,
    p_min: f64,
    p_max: f64,
    u_modes: Mat<f64>,
    modal_coeffs: Vec<Vec<f64>>,
    n_dof: usize,
    rank: usize,
}

impl PodRomPreview {
    /// Builds a rank-`max_rank` POD basis from full-order snapshots `(param_i, field_i)`.
    pub fn build(snapshots: &[(f64, Vec<f64>)], max_rank: usize) -> Result<Self, LiveError> {
        if snapshots.len() < 2 {
            return Err(LiveError::Solver(
                "POD ROM requires at least 2 snapshots".to_string(),
            ));
        }
        let n_dof = snapshots[0].1.len();
        let m = snapshots.len();
        if n_dof == 0 || snapshots.iter().any(|(_, v)| v.len() != n_dof) {
            return Err(LiveError::Solver(
                "POD ROM snapshots must be non-empty and uniform length".to_string(),
            ));
        }
        // A snapshot parameter has to be a number the ROM can interpolate
        // between. A NaN sorts to an end under `total_cmp`, which would put
        // `p_min`/`p_max` at NaN and make every hull test false - the ROM would
        // answer "unverified" for every query instead of saying the basis is bad.
        if let Some((bad, _)) = snapshots.iter().find(|(p, _)| !p.is_finite()) {
            return Err(LiveError::Solver(format!(
                "POD ROM snapshot parameter {bad} is not a finite value; a convex hull                  cannot be built from it"
            )));
        }
        let mut sorted = snapshots.to_vec();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        // `len() >= 2` is checked above, so both ends exist. The old
        // `unwrap_or(0.0)` could only have invented a parameter.
        let p_min = sorted[0].0;
        let p_max = sorted[m - 1].0;
        let params: Vec<f64> = sorted.iter().map(|s| s.0).collect();

        let mat = Mat::<f64>::from_fn(n_dof, m, |i, j| sorted[j].1[i]);
        let svd = mat
            .svd()
            .map_err(|e| LiveError::Solver(format!("POD SVD failed: {e:?}")))?;
        let rank = max_rank.clamp(1, m.min(n_dof));
        let u_full = svd.U();
        let u_modes = Mat::<f64>::from_fn(n_dof, rank, |i, k| u_full[(i, k)]);

        let mut modal_coeffs = Vec::with_capacity(m);
        for (_, field) in &sorted {
            let mut c = vec![0.0_f64; rank];
            for (k, ck) in c.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (i, &fi) in field.iter().enumerate() {
                    acc += u_modes[(i, k)] * fi;
                }
                *ck = acc;
            }
            modal_coeffs.push(c);
        }

        Ok(Self {
            params,
            p_min,
            p_max,
            u_modes,
            modal_coeffs,
            n_dof,
            rank,
        })
    }

    /// Evaluates the POD ROM at `param`. Queries outside `[p_min, p_max]` are clamped
    /// and flagged `"ROM — unverified"` so out-of-hull extrapolation is never hidden.
    pub fn evaluate(&self, param: f64) -> RomEvaluation {
        // A query that is not a number has no place in the hull: `clamp` would
        // return NaN, every mode would be scaled by NaN, and the caller would
        // hold a field of NaNs labelled "unverified". Refuse it and return no
        // field at all.
        if !param.is_finite() {
            return RomEvaluation {
                field: Vec::new(),
                verified: false,
                label: format!(
                    "ROM - refused: query {param} is not a finite parameter value, so it is                      neither inside nor outside the training hull [{:.2}, {:.2}]",
                    self.p_min, self.p_max
                ),
            };
        }
        let inside_hull = param >= self.p_min && param <= self.p_max;
        let p_clamped = param.clamp(self.p_min, self.p_max);

        // Piecewise linear interpolation in 1D parameter convex hull
        let mut idx = 0usize;
        for w in 0..(self.params.len() - 1) {
            if p_clamped >= self.params[w] && p_clamped <= self.params[w + 1] {
                idx = w;
                break;
            }
        }
        let p0 = self.params[idx];
        let p1 = self.params[idx + 1];
        let t = if (p1 - p0).abs() > 1e-12 {
            (p_clamped - p0) / (p1 - p0)
        } else {
            0.0
        };

        let mut c_interp = vec![0.0_f64; self.rank];
        for (k, ck) in c_interp.iter_mut().enumerate() {
            *ck = (1.0 - t) * self.modal_coeffs[idx][k] + t * self.modal_coeffs[idx + 1][k];
        }

        let mut field = vec![0.0_f64; self.n_dof];
        for (i, fi) in field.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, &ck) in c_interp.iter().enumerate() {
                acc += self.u_modes[(i, k)] * ck;
            }
            *fi = acc;
        }

        let label = if inside_hull {
            format!("ROM — interpolated within training hull [{:.2}, {:.2}]", self.p_min, self.p_max)
        } else {
            format!(
                "ROM — unverified (query {param:.2} outside training hull [{:.2}, {:.2}]; fallback to full solve recommended)",
                self.p_min, self.p_max
            )
        };

        RomEvaluation {
            field,
            verified: inside_hull,
            label,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn miner(stress_amp_pa: f64) -> MinerFatigueStepper {
        MinerFatigueStepper::new(
            stress_amp_pa,
            250.0e6,
            1.0e6,
            4.5,
            1.0,
            1.0e-3,
        )
    }

    /// Zero amplitude means the part is not being cycled, so the life is
    /// infinite and the damage rate is exactly zero. The old max(1e-6) on the
    /// stress ratio invented a finite life and accumulated real damage.
    #[test]
    fn a_zero_amplitude_is_an_infinite_life_not_a_floor() {
        let mut st = miner(0.0);
        let nf = st.cycles_to_failure(0.0);
        assert!(nf.is_infinite(), "life at zero amplitude must be infinite, got {nf}");
        for _ in 0..100 {
            let out = st.step().expect("a zero-amplitude step is valid");
            assert_eq!(
                out.monitors.primary_metric, 0.0,
                "no cycles means no damage, but damage reached {}",
                out.monitors.primary_metric
            );
        }
        assert_eq!(st.damage, 0.0);
    }

    /// The 1 Pa floor on the parameter update is gone: a caller's 0 Pa stays 0.
    #[test]
    fn a_zero_load_update_is_kept_as_zero_and_a_non_finite_one_is_refused() {
        let mut st = miner(120.0e6);
        let events = st
            .apply_parameter_update(&ParameterUpdate::TipLoad(0.0))
            .expect("0 Pa is a legitimate steady load");
        assert_eq!(st.stress_amp_pa, 0.0, "the 1 Pa floor is back");
        assert_eq!(events[0].new_value, 0.0);

        let bad = st.apply_parameter_update(&ParameterUpdate::TipLoad(f64::NAN));
        let msg = bad.expect_err("a NaN amplitude must be refused").to_string();
        assert!(msg.contains("stress_amp_pa"), "{msg}");
        assert_eq!(st.stress_amp_pa, 0.0, "a refused update must not mutate state");
    }

    /// A finite positive amplitude still follows Basquin, so the floor removal
    /// did not change the ordinary path.
    #[test]
    fn a_normal_amplitude_follows_the_basquin_curve() {
        let st = miner(250.0e6);
        let nf = st.cycles_to_failure(250.0e6);
        assert!((nf - 1.0e6).abs() < 1.0, "at the reference stress nf must be n_ref: {nf}");
        let half = st.cycles_to_failure(125.0e6);
        assert!(half > nf, "a lower stress must give a longer life: {half} vs {nf}");
        assert!(half.is_finite());
    }

    /// A POD ROM refuses a parameter that is not a number, and says why.
    ///
    /// `p_min`/`p_max` were read with `unwrap_or(0.0)` from a list already known
    /// to be non-empty, so the fallback could only have invented a hull. A NaN
    /// snapshot parameter sorted to an end under `total_cmp` and put both bounds
    /// at NaN, and a NaN query was clamped to NaN, scaled every mode by NaN, and
    /// came back as a field of NaNs labelled "unverified" - a number the model
    /// never produced.
    #[test]
    fn a_rom_refuses_a_parameter_that_is_not_a_number() {
        let good: Vec<(f64, Vec<f64>)> = (0..4)
            .map(|i| {
                let p = i as f64 * 0.5;
                (p, vec![1.0 + p, 2.0 - p, p * p])
            })
            .collect();

        // The ordinary path still interpolates inside the hull.
        let rom = PodRomPreview::build(&good, 2).expect("a well-formed basis builds");
        let mid = rom.evaluate(0.75);
        assert!(mid.verified, "{}", mid.label);
        assert_eq!(mid.field.len(), 3);
        assert!(mid.field.iter().all(|v| v.is_finite()));

        // Outside the hull is still answered, and still labelled unverified.
        let out = rom.evaluate(10.0);
        assert!(!out.verified);
        assert!(out.label.contains("unverified"), "{}", out.label);

        // A query that is not a number returns no field at all.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let r = rom.evaluate(bad);
            assert!(
                r.field.is_empty(),
                "a non-finite query must not produce a field: {bad}"
            );
            assert!(!r.verified);
            assert!(
                r.label.contains("refused") && r.label.contains("not a finite"),
                "the refusal must name the reason: {}",
                r.label
            );
        }

        // A NaN snapshot parameter is refused at build, by name.
        let mut bad = good.clone();
        bad[2].0 = f64::NAN;
        let err = PodRomPreview::build(&bad, 2).err().expect("NaN parameter refused");
        let msg = err.to_string();
        assert!(msg.contains("not a finite value"), "{msg}");
    }
}
