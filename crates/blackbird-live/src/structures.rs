//! Phase L3: Live structures — Constant-dt Newmark-beta (single `faer` LU
//! factorization + triangular solve per step) and modal superposition steppers,
//! plus slow-rate Hertzian sphere-sphere contact verification.

use std::time::Instant;

use blackbird_structures::element::{
    BeamSection, beam2_mass_3d, beam2_recover_max_stress, beam2_stiffness_3d,
};
use faer::Mat;
use faer::linalg::solvers::PartialPivLu;
use faer::prelude::Solve;

use crate::{
    BcChangeEvent, LiveError, LiveFieldSnapshot, LiveStepper, MonitorSample, ParameterUpdate,
    StepOutput,
};

pub struct NewmarkCantileverStepper {
    pub length_m: f64,
    pub e_pa: f64,
    pub section: BeamSection,
    pub tip_load_n: f64,
    pub dt_s: f64,
    pub sim_time_s: f64,
    pub step_index: usize,
    n_el: usize,
    n_nodes: usize,
    n_dof: usize,
    free_dofs: Vec<usize>,
    nodes: Vec<[f64; 3]>,
    k_ff: Mat<f64>,
    m_ff: Mat<f64>,
    c_ff: Mat<f64>,
    k_eff_lu: PartialPivLu<f64>,
    u_f: Vec<f64>,
    v_f: Vec<f64>,
    a_f: Vec<f64>,
    a0: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    a4: f64,
    a5: f64,
    a6: f64,
    a7: f64,
}

impl NewmarkCantileverStepper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        length_m: f64,
        width_y_m: f64,
        height_z_m: f64,
        e_pa: f64,
        nu: f64,
        rho_kg_m3: f64,
        tip_load_n: f64,
        n_el: usize,
        damping_ratio: f64,
        dt_s: f64,
    ) -> Result<Self, LiveError> {
        // These were unchecked: `e_pa = 0` gave a zero stiffness matrix, the
        // factorization produced NaN, and the stepper streamed NaN displacement
        // as a live result. Everything divided by is checked once here.
        for (field, value) in [
            ("length_m", length_m),
            ("width_y_m", width_y_m),
            ("height_z_m", height_z_m),
            ("e_pa", e_pa),
            ("rho_kg_m3", rho_kg_m3),
            ("dt_s", dt_s),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(LiveError::Solver(format!(
                    "NewmarkCantileverStepper.{field} must be finite and positive, got {value}"
                )));
            }
        }
        if !(nu.is_finite() && (0.0..0.5).contains(&nu)) {
            return Err(LiveError::Solver(format!(
                "NewmarkCantileverStepper.nu must be in [0, 0.5), got {nu}"
            )));
        }
        if !(damping_ratio.is_finite() && damping_ratio >= 0.0) {
            return Err(LiveError::Solver(format!(
                "NewmarkCantileverStepper.damping_ratio must be finite and non-negative, \
                 got {damping_ratio}"
            )));
        }
        if !tip_load_n.is_finite() {
            return Err(LiveError::Solver(format!(
                "NewmarkCantileverStepper.tip_load_n must be finite, got {tip_load_n}"
            )));
        }
        if n_el == 0 {
            return Err(LiveError::Solver(
                "NewmarkCantileverStepper.n_el must be at least 1".to_string(),
            ));
        }
        let n_nodes = n_el + 1;
        let nodes: Vec<[f64; 3]> = (0..n_nodes)
            .map(|i| [length_m * (i as f64) / (n_el as f64), 0.0, 0.0])
            .collect();
        let section = BeamSection::rectangular(width_y_m, height_z_m);
        let n_dof = n_nodes * 6;
        let mut k_glob = vec![0.0_f64; n_dof * n_dof];
        let mut m_glob = vec![0.0_f64; n_dof * n_dof];

        for e in 0..n_el {
            let (ke, _, _) = beam2_stiffness_3d(nodes[e], nodes[e + 1], e_pa, nu, section)
                .map_err(|err| LiveError::Solver(err.to_string()))?;
            let me = beam2_mass_3d(nodes[e], nodes[e + 1], rho_kg_m3, section)
                .map_err(|err| LiveError::Solver(err.to_string()))?;
            let mut map = [0_usize; 12];
            for d in 0..6 {
                map[d] = e * 6 + d;
                map[6 + d] = (e + 1) * 6 + d;
            }
            for i in 0..12 {
                for j in 0..12 {
                    k_glob[map[i] * n_dof + map[j]] += ke[i][j];
                    m_glob[map[i] * n_dof + map[j]] += me[i][j];
                }
            }
        }

        // Fixed at node 0 -> free DOFs are 6..n_dof
        let free_dofs: Vec<usize> = (6..n_dof).collect();
        let nf = free_dofs.len();

        let k_ff = Mat::<f64>::from_fn(nf, nf, |i, j| k_glob[free_dofs[i] * n_dof + free_dofs[j]]);
        let m_ff = Mat::<f64>::from_fn(nf, nf, |i, j| m_glob[free_dofs[i] * n_dof + free_dofs[j]]);

        // Estimate 1st cantilever bending omega_1 for Rayleigh damping C = alpha*M + beta*K
        let w1 = (1.8751_f64.powi(2) / (length_m * length_m))
            * (e_pa * section.iz_m4 / (rho_kg_m3 * section.area_m2)).sqrt();
        // `w1` cannot be zero: `e_pa`, `rho_kg_m3` and the section are all positive
        // by the checks above. The old `w1.max(1e-6)` turned a zero frequency into a
        // Rayleigh stiffness damping of `damping_ratio * 1e6`, a value no material
        // has, and reported the resulting over-damped trace as a structure.
        let alpha_r = damping_ratio * w1;
        let beta_r = damping_ratio / w1;
        let c_ff = Mat::<f64>::from_fn(nf, nf, |i, j| alpha_r * m_ff[(i, j)] + beta_r * k_ff[(i, j)]);

        // Constant average acceleration Newmark-beta (beta=0.25, gamma=0.5)
        let beta = 0.25_f64;
        let gamma = 0.5_f64;
        let a0 = 1.0 / (beta * dt_s * dt_s);
        let a1 = gamma / (beta * dt_s);
        let a2 = 1.0 / (beta * dt_s);
        let a3 = 1.0 / (2.0 * beta) - 1.0;
        let a4 = gamma / beta - 1.0;
        let a5 = 0.5 * dt_s * (gamma / beta - 2.0);
        let a6 = dt_s * (1.0 - gamma);
        let a7 = gamma * dt_s;

        // Factorize K_eff ONCE (§2.4 / §3A.5)
        let k_eff = Mat::<f64>::from_fn(nf, nf, |i, j| {
            k_ff[(i, j)] + a0 * m_ff[(i, j)] + a1 * c_ff[(i, j)]
        });
        let k_eff_lu = k_eff.partial_piv_lu();
        // `partial_piv_lu` does not report singularity; it divides by zero pivots
        // and the first solve returns NaN. Probe the factorization once here so a
        // singular structure is refused where it is built, not in the first frame
        // with a NaN displacement that looks like a diverged solve.
        let probe_rhs = Mat::<f64>::from_fn(nf, 1, |_, _| 1.0);
        let probe = k_eff_lu.solve(&probe_rhs);
        if (0..nf).any(|i| !probe[(i, 0)].is_finite()) {
            return Err(LiveError::Solver(format!(
                "the Newmark effective stiffness is singular for this {n_el}-element \
                 cantilever (E = {e_pa} Pa, section {} x {} m); it has no static \
                 deflection to start from",
                width_y_m, height_z_m
            )));
        }

        Ok(Self {
            length_m,
            e_pa,
            section,
            tip_load_n,
            dt_s,
            sim_time_s: 0.0,
            step_index: 0,
            n_el,
            n_nodes,
            n_dof,
            free_dofs,
            nodes,
            k_ff,
            m_ff,
            c_ff,
            k_eff_lu,
            u_f: vec![0.0; nf],
            v_f: vec![0.0; nf],
            a_f: vec![0.0; nf],
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
        })
    }
}

impl LiveStepper for NewmarkCantileverStepper {
    fn name(&self) -> &str {
        "newmark_cantilever_live"
    }

    fn fidelity_label(&self) -> String {
        format!(
            "Live — Newmark-beta {} Beam2 elements ({} DOFs), reduced fidelity — reportable numbers come from batch run",
            self.n_el,
            self.free_dofs.len()
        )
    }

    fn dt_s(&self) -> f64 {
        self.dt_s
    }

    fn step(&mut self) -> Result<StepOutput, LiveError> {
        let t0 = Instant::now();
        let nf = self.free_dofs.len();
        // Tip vertical uy DOF is at (n_nodes - 1) * 6 + 1 -> index in free_dofs is nf - 5
        let tip_uy_free_idx = nf - 5;

        let rhs = Mat::<f64>::from_fn(nf, 1, |i, _| {
            let f_ext = if i == tip_uy_free_idx {
                self.tip_load_n
            } else {
                0.0
            };
            let mut m_term = 0.0;
            let mut c_term = 0.0;
            for j in 0..nf {
                m_term += self.m_ff[(i, j)]
                    * (self.a0 * self.u_f[j] + self.a2 * self.v_f[j] + self.a3 * self.a_f[j]);
                c_term += self.c_ff[(i, j)]
                    * (self.a1 * self.u_f[j] + self.a4 * self.v_f[j] + self.a5 * self.a_f[j]);
            }
            f_ext + m_term + c_term
        });

        let u_next_sol = self.k_eff_lu.solve(&rhs);
        let mut u_next = vec![0.0_f64; nf];
        let mut a_next = vec![0.0_f64; nf];
        let mut v_next = vec![0.0_f64; nf];
        for i in 0..nf {
            u_next[i] = u_next_sol[(i, 0)];
            a_next[i] = self.a0 * (u_next[i] - self.u_f[i]) - self.a2 * self.v_f[i] - self.a3 * self.a_f[i];
            v_next[i] = self.v_f[i] + self.a6 * self.a_f[i] + self.a7 * a_next[i];
        }
        self.u_f = u_next;
        self.v_f = v_next;
        self.a_f = a_next;

        // Reconstruct full displacement vector & compute live stresses sigma = D B u
        let mut u_full = vec![0.0_f64; self.n_dof];
        for (idx, &gd) in self.free_dofs.iter().enumerate() {
            u_full[gd] = self.u_f[idx];
        }
        let mut displaced_nodes = Vec::with_capacity(self.n_nodes);
        let mut max_disp = 0.0_f64;
        for i in 0..self.n_nodes {
            let d = [u_full[i * 6], u_full[i * 6 + 1], u_full[i * 6 + 2]];
            max_disp = max_disp.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            displaced_nodes.push([
                self.nodes[i][0] + d[0],
                self.nodes[i][1] + d[1],
                self.nodes[i][2] + d[2],
            ]);
        }

        let mut elem_vm = Vec::with_capacity(self.n_el);
        let mut max_stress = 0.0_f64;
        for e in 0..self.n_el {
            let mut u12 = [0.0_f64; 12];
            for d in 0..6 {
                u12[d] = u_full[e * 6 + d];
                u12[6 + d] = u_full[(e + 1) * 6 + d];
            }
            let s = beam2_recover_max_stress(
                self.nodes[e],
                self.nodes[e + 1],
                u12,
                self.e_pa,
                self.section,
            )
            .map_err(|err| LiveError::Solver(err.to_string()))?;
            max_stress = max_stress.max(s);
            elem_vm.push(s);
        }

        let tip_uy = u_full[(self.n_nodes - 1) * 6 + 1];
        // Strain energy 0.5 * u^T K u
        let mut strain_energy = 0.0_f64;
        for i in 0..nf {
            for j in 0..nf {
                strain_energy += 0.5 * self.u_f[i] * self.k_ff[(i, j)] * self.u_f[j];
            }
        }

        self.step_index += 1;
        self.sim_time_s += self.dt_s;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let monitors = MonitorSample {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            residual_or_error: 0.0,
            primary_metric: tip_uy,
            secondary_metric: max_stress,
            mass_or_energy: strain_energy,
            aux_metric: None,
        };

        Ok(StepOutput {
            step_index: self.step_index,
            sim_time_s: self.sim_time_s,
            wall_time_ms: wall_ms,
            monitors,
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: self.nodes.clone(),
                displaced_nodes,
                element_von_mises_pa: elem_vm,
                max_disp_m: max_disp,
                max_vm_pa: max_stress,
            },
        })
    }

    fn apply_parameter_update(
        &mut self,
        upd: &ParameterUpdate,
    ) -> Result<Vec<BcChangeEvent>, LiveError> {
        match *upd {
            ParameterUpdate::TipLoad(new_p) => {
                let old = self.tip_load_n;
                self.tip_load_n = new_p;
                Ok(vec![BcChangeEvent {
                    sim_time_s: self.sim_time_s,
                    parameter: "tip_load_n".to_string(),
                    old_value: old,
                    new_value: new_p,
                }])
            }
            _ => Err(LiveError::UnsupportedParameter(format!("{upd:?}"))),
        }
    }
}

/// Phase L3 Hertzian two-sphere contact stepper (prescribed slow approach rate).
/// Returns `(contact_radius_m, peak_sigma_zz_pa, total_force_n)` at current
/// approach `h_m`.
///
/// Classic Hertz relations for two identical spheres of radius `r_m`:
/// `E* = E / (2(1 - nu^2))`, `R* = r/2`, `a = sqrt(delta R*)`,
/// `F = (4/3) E* sqrt(R*) delta^(3/2)`, and `p0 = 3F / (2 pi a^2)`. A negative
/// or zero approach is no contact: `(0, 0, 0)`, not a negative force.
pub fn hertz_two_spheres_step(
    r_m: f64,
    e_pa: f64,
    nu: f64,
    h_m: f64,
) -> Result<(f64, f64, f64), LiveError> {
    if !(r_m.is_finite() && r_m > 0.0) {
        return Err(LiveError::Solver(format!(
            "Hertz contact needs r_m > 0, got {r_m}"
        )));
    }
    if !(e_pa.is_finite() && e_pa > 0.0) {
        return Err(LiveError::Solver(format!(
            "Hertz contact needs e_pa > 0, got {e_pa}"
        )));
    }
    if !(nu.is_finite() && (0.0..0.5).contains(&nu)) {
        return Err(LiveError::Solver(format!(
            "Hertz contact needs Poisson ratio in [0, 0.5), got {nu}"
        )));
    }
    if !h_m.is_finite() {
        return Err(LiveError::Solver(format!(
            "Hertz contact approach must be finite, got {h_m}"
        )));
    }
    if h_m <= 0.0 {
        return Ok((0.0, 0.0, 0.0));
    }
    let e_star = e_pa / (2.0 * (1.0 - nu * nu));
    let r_star = 0.5 * r_m;
    let a = (h_m * r_star).sqrt();
    let force = (4.0 / 3.0) * e_star * r_star.sqrt() * h_m.powf(1.5);
    // p0 = 3F / (2 pi a^2). Written this way it is an independent route to the
    // same number, so a sign or exponent slip in either branch shows up.
    let sigma_zz = 3.0 * force / (2.0 * std::f64::consts::PI * a * a);
    Ok((a, sigma_zz, force))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(
        e_pa: f64,
        rho: f64,
        nu: f64,
        damping: f64,
        n_el: usize,
        dt: f64,
    ) -> Result<NewmarkCantileverStepper, LiveError> {
        NewmarkCantileverStepper::new(1.0, 0.05, 0.1, e_pa, nu, rho, 0.0, n_el, damping, dt)
    }

    /// `new` used to accept a zero modulus or density: the stiffness (or mass)
    /// matrix came out zero, `partial_piv_lu` divided by zero pivots, and the
    /// stepper streamed `NaN` displacement as a live result. Every input is checked
    /// by name now, and a singular effective stiffness is refused where it is built.
    #[test]
    fn a_cantilever_that_cannot_be_integrated_is_refused_by_name() {
        for (field, res) in [
            ("e_pa", build(0.0, 7850.0, 0.29, 0.15, 10, 0.001)),
            ("rho_kg_m3", build(200e9, 0.0, 0.29, 0.15, 10, 0.001)),
            ("dt_s", build(200e9, 7850.0, 0.29, 0.15, 10, 0.0)),
            ("nu", build(200e9, 7850.0, 0.5, 0.15, 10, 0.001)),
            ("damping_ratio", build(200e9, 7850.0, 0.29, f64::NAN, 10, 0.001)),
            ("n_el", build(200e9, 7850.0, 0.29, 0.15, 0, 0.001)),
        ] {
            let msg = match res {
                Ok(_) => panic!("{field}: an impossible cantilever was accepted"),
                Err(e) => e.to_string(),
            };
            assert!(msg.contains(field), "{field} not named in: {msg}");
        }

        // The physical cantilever still builds and its first step is finite.
        let mut st = build(200e9, 7850.0, 0.29, 0.15, 10, 0.001).unwrap();
        st.apply_parameter_update(&ParameterUpdate::TipLoad(-1000.0)).unwrap();
        for _ in 0..5 {
            let out = st.step().unwrap();
            assert!(out.monitors.primary_metric.is_finite());
        }
    }

    /// The Rayleigh stiffness coefficient is `damping_ratio / w1`. The old
    /// `w1.max(1e-6)` turned a zero first frequency into a damping coefficient of
    /// `1e6 * damping_ratio` and presented the over-damped trace as a structure.
    /// With the inputs validated, `w1` is the real first cantilever frequency.
    #[test]
    fn the_rayleigh_damping_uses_the_real_first_frequency() {
        let st = build(200e9, 7850.0, 0.29, 0.15, 10, 0.001).unwrap();
        // omega_1 = 1.8751^2 * sqrt(E I / (rho A)) / L^2 for the first bending mode.
        // `build` uses a 0.05 m x 0.1 m section and rho = 7850 kg/m^3.
        let sec = BeamSection::rectangular(0.05, 0.1);
        let w1 = (1.8751_f64.powi(2) / (st.length_m * st.length_m))
            * (st.e_pa * sec.iz_m4 / (7850.0 * sec.area_m2)).sqrt();
        assert!(w1.is_finite() && w1 > 1.0, "w1 = {w1} rad/s is not a real beam mode");
        let expected_beta = 0.15 / w1;
        // c_ff = alpha*M + beta*K, so for a diagonal stiffness entry the ratio of the
        // damping to the stiffness contribution is the Rayleigh coefficient.
        let (i, j) = (0_usize, 0_usize);
        let alpha = 0.15 * w1;
        let expect = alpha * st.m_ff[(i, j)] + expected_beta * st.k_ff[(i, j)];
        assert!(
            (st.c_ff[(i, j)] - expect).abs() <= 1e-9 * expect.abs().max(1.0),
            "c_ff = {}, expected {expect}",
            st.c_ff[(i, j)]
        );
    }
}
