//! Phase P6.3: Aeroacoustics — Ffowcs Williams-Hawkings (FWH) far-field
//! loading noise + 1D Helmholtz FEM acoustic duct modal solver.
//!
//! Scope, stated plainly:
//! - The far-field term is the **compact dipole** (loading) term only, with the
//!   retarded-time delay dropped (observer in the far field, source small compared
//!   with the acoustic wavelength). Thickness and quadrupole terms are not modelled.
//! - The input is an unsteady **force** history in newtons. Passing a pressure
//!   history in Pa is a unit error and will give a wrong level.

use faer::Mat;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// How far below the largest eigenvalue a returned duct mode may sit, relative
/// to it.
///
/// The eigensolver works on `M^-1 K` for a 1D duct, whose non-zero eigenvalues
/// are `omega^2 = (n*pi*c/L)^2`. A genuine mode is of the same order as the
/// largest one, so a mode whose eigenvalue is more than this far down is
/// round-off from the null space, not a frequency.
///
/// This replaces an **absolute** floor of `1e-3` on the eigenvalue, which was a
/// frequency filter in disguise: with `c = 343 m/s`, `lambda = 1e-3` is
/// `f = 1.72 Hz`, so every mode of a duct longer than about 100 m was silently
/// dropped. A 200 m duct lost its first two modes (0.86 Hz and 1.72 Hz) and the
/// caller received a list that started at the third.
pub const MODE_EIGENVALUE_RELATIVE_FLOOR: f64 = 1.0e-10;

/// Smallest pressure the level is evaluated at, pascals.
///
/// `20 log10(0 / p_ref)` is `-inf`, and `serde_json` cannot carry a non-finite
/// float at all, so a history with no pressure fluctuation would either panic on
/// serialisation or have to be reported as a finite level it does not have. The
/// double-precision minimum positive normal is used as the evaluation point and
/// `FwhResult::has_loading_noise` is `false`, so a reader is told there was no
/// signal instead of being given a number that looks like one. This is a
/// *numerical evaluation floor*, not a model of silence.
const OASPL_P_RMS_FLOOR_PA: f64 = f64::MIN_POSITIVE;

#[derive(Debug, Error)]
pub enum AcousticsError {
    #[error("duct length must be positive and finite, got {0} m")]
    BadDuctLength(f64),
    #[error("speed of sound must be positive and finite, got {0} m/s")]
    BadSoundSpeed(f64),
    #[error("Helmholtz eigensolve failed: {0}")]
    EigenFailed(String),
    #[error(
        "the duct needs at least one element, got {0}; a single element is a coarse \
         but solvable mesh, and the count is never raised silently"
    )]
    BadElementCount(usize),
    #[error(
        "observer distance must be positive and finite: the compact dipole divides by it, \
         and an observer at the source has no far field"
    )]
    BadObserverDistance(f64),
    #[error("the force history must be non-empty and dt must be positive and finite, got {0} s")]
    BadHistory(f64),
    #[error("the force history carries a non-finite sample at index {0}")]
    NonFiniteForce(usize),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FwhResult {
    pub observer_distance_m: f64,
    pub p_rms_pa: f64,
    /// Overall sound pressure level, `20 log10(p_rms / 20 uPa)`.
    ///
    /// This used to be `0.0` whenever `p_rms <= 1e-12`, i.e. a history with no
    /// loading noise was reported as *0 dB SPL* — the threshold of hearing,
    /// 20 uPa. A history with no loading noise now reports the double-precision
    /// floor of the formula (about -6.6e3 dB) and `has_loading_noise = false`.
    pub oaspl_db: f64,
    /// False when the history produced no pressure fluctuation at all.
    pub has_loading_noise: bool,
    pub pressure_history_pa: Vec<f64>,
}

/// Computes far-field FWH loading-noise pressure `p'(t)` (Farassat 1A compact
/// dipole approximation) from an unsteady aerodynamic force history `force_history_n`
/// in newtons.
pub fn solve_fwh_compact_dipole(
    force_history_n: &[f64],
    dt_s: f64,
    observer_pos_m: [f64; 3],
    c_sound_m_s: f64,
) -> Result<FwhResult, AcousticsError> {
    // Every one of these was taken on trust. A zero observer distance was
    // floored to 1 mm (so "at the source" returned a finite level), a zero
    // `dt` divided the force difference by zero, and an empty history returned
    // a clean-looking 0 dB.
    if !dt_s.is_finite() || dt_s <= 0.0 || force_history_n.is_empty() {
        return Err(AcousticsError::BadHistory(dt_s));
    }
    if !c_sound_m_s.is_finite() || c_sound_m_s <= 0.0 {
        return Err(AcousticsError::BadSoundSpeed(c_sound_m_s));
    }
    if let Some(i) = force_history_n.iter().position(|v| !v.is_finite()) {
        return Err(AcousticsError::NonFiniteForce(i));
    }
    let r = (observer_pos_m[0].powi(2) + observer_pos_m[1].powi(2) + observer_pos_m[2].powi(2))
        .sqrt();
    if !r.is_finite() || r <= 0.0 {
        return Err(AcousticsError::BadObserverDistance(r));
    }
    let cos_theta = observer_pos_m[2] / r;
    let coeff = cos_theta / (4.0 * std::f64::consts::PI * c_sound_m_s * r);

    let mut p_hist = Vec::with_capacity(force_history_n.len());
    for i in 0..force_history_n.len() {
        let df_dt = if i == 0 && force_history_n.len() > 1 {
            (force_history_n[1] - force_history_n[0]) / dt_s
        } else if i + 1 == force_history_n.len() && i > 0 {
            (force_history_n[i] - force_history_n[i - 1]) / dt_s
        } else if force_history_n.len() > 2 {
            (force_history_n[i + 1] - force_history_n[i - 1]) / (2.0 * dt_s)
        } else {
            0.0
        };
        p_hist.push(coeff * df_dt);
    }

    // The history is known non-empty: an empty one was refused above, so the
    // divisor needs no `max(1)`.
    debug_assert!(!p_hist.is_empty());
    let mean_sq = p_hist.iter().map(|p| p * p).sum::<f64>() / (p_hist.len() as f64);
    let p_rms_pa = mean_sq.sqrt();
    let p_ref = 20.0e-6_f64;
    let has_loading_noise = p_rms_pa > 0.0 && p_rms_pa.is_finite();
    // No special case for a quiet history: log10 reports the real (very
    // negative) level, and `has_loading_noise` says there was no signal. The
    // old `0.0` branch claimed the threshold of hearing for silence.
    let oaspl_db = 20.0 * (p_rms_pa.max(OASPL_P_RMS_FLOOR_PA) / p_ref).log10();

    Ok(FwhResult {
        observer_distance_m: r,
        p_rms_pa,
        oaspl_db,
        has_loading_noise,
        pressure_history_pa: p_hist,
    })
}

/// One observer on an arc: angle from the force axis, and the level there.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectivityPoint {
    /// Angle from the force direction (`+z`), degrees. 90 deg is broadside.
    pub angle_deg: f64,
    pub observer_pos_m: [f64; 3],
    pub p_rms_pa: f64,
    pub oaspl_db: f64,
}

/// Far-field directivity of the same compact dipole seen from many angles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectivitySweep {
    pub radius_m: f64,
    pub points: Vec<DirectivityPoint>,
    /// Angle of the loudest point, degrees.
    pub peak_angle_deg: f64,
    pub peak_oaspl_db: f64,
}

/// Sweeps one force history over an observer arc in the `x`-`z` plane.
///
/// The force is along `+z`, so the compact-dipole pattern `cos(theta)` has a
/// null broadside (90 deg) and is loudest on the axis. Each observer is the
/// same retarded-time solve, so the arc is a measurement of the model's own
/// directivity rather than a curve fitted to it.
pub fn solve_fwh_observer_arc(
    force_history_n: &[f64],
    dt_s: f64,
    radius_m: f64,
    n_angles: usize,
    c_sound_m_s: f64,
) -> Result<DirectivitySweep, AcousticsError> {
    if !(radius_m.is_finite() && radius_m > 0.0) {
        return Err(AcousticsError::BadObserverDistance(radius_m));
    }
    if n_angles < 2 {
        return Err(AcousticsError::BadHistory(n_angles as f64));
    }
    let mut points = Vec::with_capacity(n_angles);
    for i in 0..n_angles {
        let angle_deg = 180.0 * i as f64 / (n_angles - 1) as f64;
        let th = angle_deg.to_radians();
        let pos = [radius_m * th.sin(), 0.0, radius_m * th.cos()];
        let r = solve_fwh_compact_dipole(force_history_n, dt_s, pos, c_sound_m_s)?;
        points.push(DirectivityPoint {
            angle_deg,
            observer_pos_m: pos,
            p_rms_pa: r.p_rms_pa,
            oaspl_db: r.oaspl_db,
        });
    }
    let peak = points
        .iter()
        .max_by(|a, b| a.p_rms_pa.total_cmp(&b.p_rms_pa))
        .expect("at least two points");
    Ok(DirectivitySweep {
        radius_m,
        peak_angle_deg: peak.angle_deg,
        peak_oaspl_db: peak.oaspl_db,
        points,
    })
}

/// Computes natural acoustic frequencies `f_n` (Hz) of a 1D closed-closed duct of length `L`
/// via linear FEM (`K * p = omega^2 * M * p`) using `faer` eigendecomposition.
///
/// Returns `AcousticsError` for a non-physical duct or sound speed instead of
/// panicking inside a eigensolver.
pub fn solve_helmholtz_duct_modes_hz(
    length_m: f64,
    c_sound_m_s: f64,
    n_el: usize,
) -> Result<Vec<f64>, AcousticsError> {
    if !length_m.is_finite() || length_m <= 0.0 {
        return Err(AcousticsError::BadDuctLength(length_m));
    }
    if !c_sound_m_s.is_finite() || c_sound_m_s <= 0.0 {
        return Err(AcousticsError::BadSoundSpeed(c_sound_m_s));
    }
    // The element count is a resolution the caller chose. It used to be raised
    // to 4 by `n_el.max(4)`, so a request for a 1-element duct silently solved a
    // 4-element one and reported a different frequency. One element is coarse (its
    // single non-zero eigenvalue is `12c^2/L^2` against the exact `pi^2 c^2/L^2`)
    // but it is the caller's number; only an empty mesh is refused.
    if n_el == 0 {
        return Err(AcousticsError::BadElementCount(n_el));
    }
    let n_nodes = n_el + 1;
    let h = length_m / (n_el as f64);
    let mut k_mat = Mat::<f64>::zeros(n_nodes, n_nodes);
    let mut m_mat = Mat::<f64>::zeros(n_nodes, n_nodes);

    for e in 0..n_el {
        let ke = 1.0 / h;
        k_mat[(e, e)] += ke;
        k_mat[(e, e + 1)] -= ke;
        k_mat[(e + 1, e)] -= ke;
        k_mat[(e + 1, e + 1)] += ke;

        let m_diag = h / 3.0;
        let m_off = h / 6.0;
        m_mat[(e, e)] += m_diag;
        m_mat[(e, e + 1)] += m_off;
        m_mat[(e + 1, e)] += m_off;
        m_mat[(e + 1, e + 1)] += m_diag;
    }

    // Solve M^-1 K via symmetric Cholesky-free generalized transform M_lumped^(-1/2) K M_lumped^(-1/2)
    // or exact M^-1 K with `faer` self-adjoint eigensolver
    let m_inv_k = {
        let m_lu = faer::linalg::solvers::PartialPivLu::new(m_mat.as_ref());
        use faer::prelude::Solve;
        m_lu.solve(&k_mat)
    };
    let eig = m_inv_k
        .eigen()
        .map_err(|e| AcousticsError::EigenFailed(format!("{e:?}")))?;
    let lambdas: Vec<f64> = eig.S().column_vector().iter().map(|c| c.re).collect();
    // Relative cutoff, not an absolute one: see MODE_EIGENVALUE_RELATIVE_FLOOR.
    let lam_max = lambdas.iter().copied().filter(|v| v.is_finite()).fold(0.0_f64, f64::max);
    let cutoff = MODE_EIGENVALUE_RELATIVE_FLOOR * lam_max;
    let mut freqs: Vec<f64> = lambdas
        .into_iter()
        .filter_map(|lam| {
            if lam.is_finite() && lam > cutoff && lam > 0.0 {
                Some(c_sound_m_s * lam.sqrt() / (2.0 * std::f64::consts::PI))
            } else {
                None
            }
        })
        .collect();
    freqs.sort_by(f64::total_cmp);
    Ok(freqs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwh_dipole_and_helmholtz_duct_modes_match_theory() {
        // Closed-closed 1 m duct at c = 343 m/s -> f_1 = 171.5 Hz, f_2 = 343.0 Hz
        let modes = solve_helmholtz_duct_modes_hz(1.0, 343.0, 40).expect("duct modes");
        let f1_ref = 343.0 / 2.0;
        let f2_ref = 343.0;
        assert!((modes[0] - f1_ref).abs() / f1_ref < 0.01, "f1={}", modes[0]);
        assert!((modes[1] - f2_ref).abs() / f2_ref < 0.01, "f2={}", modes[1]);

        // Non-physical input is a structured error, not a panic.
        assert!(matches!(
            solve_helmholtz_duct_modes_hz(0.0, 343.0, 20),
            Err(AcousticsError::BadDuctLength(_))
        ));
        assert!(matches!(
            solve_helmholtz_duct_modes_hz(1.0, -1.0, 20),
            Err(AcousticsError::BadSoundSpeed(_))
        ));

        // Sinusoidal lift at 50 Hz -> finite OASPL
        let dt = 0.001;
        let f_hist: Vec<f64> = (0..200)
            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * dt).sin())
            .collect();
    let fwh = solve_fwh_compact_dipole(&f_hist, dt, [0.0, 0.0, 10.0], 343.0)
            .expect("valid history");
        assert!(fwh.oaspl_db > 50.0 && fwh.oaspl_db < 130.0);
    }

    /// The mode filter used to be an **absolute** eigenvalue floor of `1e-3`,
    /// which is a frequency floor in disguise: with `c = 343 m/s` it discarded
    /// everything below 1.72 Hz, so a 200 m duct lost its first two modes and the
    /// caller received a list starting at the third.
    #[test]
    fn a_long_duct_keeps_its_lowest_modes() {
        let c = 343.0_f64;
        for (len_m, n_el) in [(1.0_f64, 40_usize), (100.0, 80), (200.0, 120), (1000.0, 200)] {
            let modes = solve_helmholtz_duct_modes_hz(len_m, c, n_el).expect("duct modes");
            assert!(!modes.is_empty(), "{len_m} m duct returned no modes");
            let f1_ref = c / (2.0 * len_m);
            assert!(
                (modes[0] - f1_ref).abs() / f1_ref < 0.02,
                "{len_m} m duct: first mode {} Hz vs exact {f1_ref:.3} Hz",
                modes[0]
            );
            let f2_ref = c / len_m;
            assert!(
                (modes[1] - f2_ref).abs() / f2_ref < 0.02,
                "{len_m} m duct: second mode {} Hz vs exact {f2_ref:.3} Hz",
                modes[1]
            );
        }
    }

    /// The element count is a resolution, never raised: `n_el.max(4)` made a
    /// request for one element silently solve a four-element duct. An empty mesh is
    /// refused by name.
    #[test]
    fn the_element_count_is_honoured_and_an_empty_mesh_is_refused() {
        let one = solve_helmholtz_duct_modes_hz(1.0, 343.0, 1).expect("one element is solvable");
        let four = solve_helmholtz_duct_modes_hz(1.0, 343.0, 4).expect("four elements");
        assert_eq!(one.len(), 1, "a 2-node mesh has one non-zero mode");
        assert_eq!(four.len(), 4);
        assert!(
            (one[0] - four[0]).abs() > 1.0,
            "one element must not report the four-element frequency: {} vs {}",
            one[0],
            four[0]
        );
        assert!(matches!(
            solve_helmholtz_duct_modes_hz(1.0, 343.0, 0),
            Err(AcousticsError::BadElementCount(0))
        ));
    }

    #[test]
    fn an_observer_at_the_source_is_refused_not_floored() {
        // The old code used `r.max(1e-3)`: asking for the pressure *at* the
        // source returned the level of an observer 1 mm away.
        let hist: Vec<f64> = (0..16).map(|i| i as f64).collect();
        let err = solve_fwh_compact_dipole(&hist, 1e-3, [0.0, 0.0, 0.0], 343.0)
            .expect_err("an observer at the source has no far field");
        assert!(err.to_string().contains("observer distance"), "{err}");

        // A zero step divides the force difference by zero; an empty history
        // has no level at all.
        let err = solve_fwh_compact_dipole(&hist, 0.0, [0.0, 0.0, 10.0], 343.0)
            .expect_err("a zero step must be refused");
        assert!(err.to_string().contains("dt"), "{err}");
        let err = solve_fwh_compact_dipole(&[], 1e-3, [0.0, 0.0, 10.0], 343.0)
            .expect_err("an empty history must be refused");
        assert!(err.to_string().contains("non-empty"), "{err}");
        let mut bad = hist.clone();
        bad[3] = f64::NAN;
        let err = solve_fwh_compact_dipole(&bad, 1e-3, [0.0, 0.0, 10.0], 343.0)
            .expect_err("a NaN sample must be refused");
        assert!(err.to_string().contains("index 3"), "{err}");
    }

    #[test]
    fn a_silent_history_is_not_reported_as_zero_db() {
        // A constant force has dF/dt = 0 everywhere: no loading noise. The old
        // code returned `oaspl_db = 0.0`, i.e. the threshold of hearing.
        let steady = vec![5.0_f64; 32];
        let fwh = solve_fwh_compact_dipole(&steady, 1e-3, [0.0, 0.0, 10.0], 343.0)
            .expect("a constant history is legal");
        assert!(!fwh.has_loading_noise);
        assert_eq!(fwh.p_rms_pa, 0.0);
        assert!(
            fwh.oaspl_db < -1000.0,
            "silence must not read as 0 dB, got {} dB",
            fwh.oaspl_db
        );

        // An oscillating history is flagged and lands in a physical band.
        let hist: Vec<f64> = (0..200)
            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 50.0 * (i as f64) * 1e-3).sin())
            .collect();
        let loud = solve_fwh_compact_dipole(&hist, 1e-3, [0.0, 0.0, 10.0], 343.0)
            .expect("valid history");
        assert!(loud.has_loading_noise);
        assert!(loud.oaspl_db > 50.0 && loud.oaspl_db < 130.0, "{}", loud.oaspl_db);
    }

    #[test]
    fn dipole_level_scales_with_force_rate() {
        // p' = cos(theta) / (4 pi c r) * dF/dt: doubling dF/dt must add 6.02 dB.
        let dt = 1e-3;
        let make = |amp: f64| -> Vec<f64> {
            (0..64)
                .map(|i| amp * (2.0 * std::f64::consts::PI * 100.0 * (i as f64) * dt).sin())
                .collect()
        };
        let a = solve_fwh_compact_dipole(&make(1.0), dt, [0.0, 0.0, 5.0], 343.0).expect("a");
        let b = solve_fwh_compact_dipole(&make(2.0), dt, [0.0, 0.0, 5.0], 343.0).expect("b");
        let delta_db = b.oaspl_db - a.oaspl_db;
        assert!((delta_db - 6.0206).abs() < 0.01, "delta={delta_db} dB");

        // ... and with the inverse distance: doubling the range drops it by the same amount.
        let far = solve_fwh_compact_dipole(&make(1.0), dt, [0.0, 0.0, 10.0], 343.0).expect("far");
        let d2 = a.oaspl_db - far.oaspl_db;
        assert!((d2 - 6.0206).abs() < 0.01, "range delta={d2} dB");
    }

    /// Item 9 gate: inverse-square fall, a broadside null, and the closed-form
    /// `cos(theta)` directivity.
    #[test]
    fn an_observer_arc_measures_the_compact_dipole_directivity() {
        // A steady sinusoidal force: one tone, no broadband content.
        let dt = 1.0e-4;
        let n = 400;
        let hist: Vec<f64> = (0..n)
            .map(|i| 10.0 * (2.0 * std::f64::consts::PI * 200.0 * i as f64 * dt).sin())
            .collect();
        let c = 343.0;

        let near = solve_fwh_observer_arc(&hist, dt, 5.0, 19, c).unwrap();
        let far = solve_fwh_observer_arc(&hist, dt, 10.0, 19, c).unwrap();
        let ratio = near.points[0].p_rms_pa / far.points[0].p_rms_pa;
        println!("arc: r 5 vs 10 m on axis: p_rms ratio {ratio:.6} (expect 2)");
        assert!(
            (ratio - 2.0).abs() / 2.0 < 0.01,
            "far field must fall as 1/r, got a ratio of {ratio}"
        );

        let broadside = near
            .points
            .iter()
            .min_by(|a, b| (a.angle_deg - 90.0).abs().total_cmp(&(b.angle_deg - 90.0).abs()))
            .unwrap();
        println!("broadside point: {} deg, p_rms {:.3e}", broadside.angle_deg, broadside.p_rms_pa);
        assert!(
            broadside.p_rms_pa < 1e-9 * near.peak_oaspl_db.abs().max(1.0),
            "the dipole must have a null at 90 deg, got p_rms {}",
            broadside.p_rms_pa
        );

        // Directivity: p(theta) / p(0) = cos(theta), within 2%.
        let on_axis = near.points.first().unwrap().p_rms_pa;
        for p in &near.points {
            if p.angle_deg > 80.0 && p.angle_deg < 100.0 {
                continue;
            }
            let expected = p.angle_deg.to_radians().cos().abs();
            // Near the null the relative error is meaningless: skip those
            // angles instead of dividing by a floored cosine.
            if expected < 1e-2 {
                continue;
            }
            let got = p.p_rms_pa / on_axis;
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 0.02,
                "at {} deg the sweep gives {got:.6}, closed form {expected:.6} ({:.2}%)",
                p.angle_deg,
                100.0 * rel
            );
        }
    }
}
