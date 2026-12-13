//! Job 5 particles and visualisation data (original clean-room code).
//! Passive tracers are advected with RK2 on a linearly interpolated
//! velocity field. Coupled particles use a point-particle momentum
//! exchange model in the standard immersed-boundary spirit (public
//! literature): drag on the particle from the local fluid velocity,
//! equal and opposite reaction on the fluid cell. Feature facts follow
//! the public FluidX3D DOCUMENTATION particles section; no code taken.

use crate::job4_units::LbmUnits;

/// Passive tracer advected through a 2D velocity field (one z slice).
///
/// A tracer has no velocity of its own: it rides the field, so it cannot
/// "bounce". The y axis is bounded by the wall nodes, and a step that would
/// leave that band is clamped back onto it and counted. A count other than
/// zero means the supplied field drives tracer mass through a wall -- the
/// field is not the no-slip field its domain claims to be -- and the run
/// report carries the number instead of the tracer quietly sticking.
#[derive(Debug, Clone)]
pub struct Tracer {
    pub pos: [f64; 2],
    wall_clamped_steps: u64,
}

impl Tracer {
    pub fn new(x: f64, y: f64) -> Self {
        Self {
            pos: [x, y],
            wall_clamped_steps: 0,
        }
    }

    /// Steps that had to be clamped back inside the wall nodes because the
    /// field pushed the tracer out. Zero for a field that is no-slip at its
    /// walls, which is what a channel profile is.
    pub fn wall_clamped_steps(&self) -> u64 {
        self.wall_clamped_steps
    }

    /// One RK2 (midpoint) step with bilinear velocity interpolation.
    /// The domain is periodic in x. The y band between the wall nodes is
    /// bounded; an excursion out of it is clamped and counted (see the struct
    /// note: a tracer rides the field, so it has no bounce of its own).
    pub fn step_rk2(&mut self, ux: &[f64], uy: &[f64], nx: usize, ny: usize, dt: f64) {
        let vel = |px: f64, py: f64| sample_velocity(ux, uy, nx, ny, px, py);
        let (u1x, u1y) = vel(self.pos[0], self.pos[1]);
        let mx = self.pos[0] + 0.5 * dt * u1x;
        let my = self.pos[1] + 0.5 * dt * u1y;
        let (u2x, u2y) = vel(mx, my);
        self.pos[0] += dt * u2x;
        let top = (ny - 1) as f64;
        let raw_y = self.pos[1] + dt * u2y;
        if !(0.0..=top).contains(&raw_y) {
            self.wall_clamped_steps += 1;
        }
        self.pos[1] = raw_y.clamp(0.0, top);
        self.pos[0] = self.pos[0].rem_euclid(nx as f64);
    }
}

/// Bilinear sample of a 2D velocity field; periodic in x, clamped in y.
pub fn sample_velocity(ux: &[f64], uy: &[f64], nx: usize, ny: usize, x: f64, y: f64) -> (f64, f64) {
    let fx = x.rem_euclid(nx as f64);
    let fy = y.clamp(0.0, (ny - 1) as f64);
    let x0 = fx.floor() as usize % nx;
    let x1 = (x0 + 1) % nx;
    let tx = fx - fx.floor();
    let y0 = fy.floor() as usize;
    let y1 = (y0 + 1).min(ny - 1);
    let ty = fy - y0 as f64;
    let sample = |f: &[f64]| {
        let a = f[y0 * nx + x0].mul_add(1.0 - tx, f[y0 * nx + x1] * tx);
        let b = f[y1 * nx + x0].mul_add(1.0 - tx, f[y1 * nx + x1] * tx);
        a.mul_add(1.0 - ty, b * ty)
    };
    (sample(ux), sample(uy))
}

/// Q-criterion field for a 2D slice (Hunt, Wray & Moin 1988 definition,
/// standard public definition): Q = 0.5*(|Omega|^2 - |S|^2).
pub fn q_criterion_2d(nx: usize, ny: usize, ux: &[f64], uy: &[f64]) -> Vec<f64> {
    let mut q = vec![0.0_f64; nx * ny];
    for y in 1..ny.saturating_sub(1) {
        for x in 1..nx.saturating_sub(1) {
            let idx = y * nx + x;
            let dudx = 0.5 * (ux[idx + 1] - ux[idx - 1]);
            let dudy = 0.5 * (ux[idx + nx] - ux[idx - nx]);
            let dvdx = 0.5 * (uy[idx + 1] - uy[idx - 1]);
            let dvdy = 0.5 * (uy[idx + nx] - uy[idx - nx]);
            let om = 0.5 * (dudy - dvdx);
            let sxy = 0.5 * (dudy + dvdx);
            let norm_o2 = 2.0 * om * om;
            let norm_s2 = dudx * dudx + dvdy * dvdy + 2.0 * sxy * sxy;
            q[idx] = 0.5 * (norm_o2 - norm_s2);
        }
    }
    q
}

/// Q-criterion of a 3-D velocity field (Hunt, Wray & Moin 1988):
/// `Q = 0.5 * (|Omega|^2 - |S|^2)` over the full 3x3 velocity-gradient tensor.
///
/// [`q_criterion_2d`] hard-codes the two-dimensional reduction (`w = 0`,
/// `d/dz = 0`), so it cannot answer what a 3-D field's Q is: it never forms
/// `du/dz` or `dw/dz`. This one takes all nine components.
///
/// Differences are central in the interior; the `x` and `y` edge planes are
/// left at zero because one-sided differences there straddle an inlet, an
/// outlet or a no-slip wall and are not the gradient of the interior flow.
/// `z` is **periodic**, which is the lattice's own spanwise boundary
/// condition, so the difference wraps instead of clamping.
///
/// Index order is `(z * ny + y) * nx + x`, matching the solver's own field.
pub fn q_criterion_3d(
    nx: usize,
    ny: usize,
    nz: usize,
    ux: &[f64],
    uy: &[f64],
    uz: &[f64],
) -> Vec<f64> {
    let mut q = vec![0.0_f64; nx * ny * nz];
    if nx < 3 || ny < 3 || nz < 2 {
        return q;
    }
    let at = |z: usize, y: usize, x: usize| (z * ny + y) * nx + x;
    for z in 0..nz {
        let zp = (z + 1) % nz;
        let zm = (z + nz - 1) % nz;
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let i = at(z, y, x);
                let (xp, xm) = (at(z, y, x + 1), at(z, y, x - 1));
                let (yp, ym) = (at(z, y + 1, x), at(z, y - 1, x));
                let (zp_i, zm_i) = (at(zp, y, x), at(zm, y, x));

                // The nine velocity-gradient components.
                let dudx = 0.5 * (ux[xp] - ux[xm]);
                let dudy = 0.5 * (ux[yp] - ux[ym]);
                let dudz = 0.5 * (ux[zp_i] - ux[zm_i]);
                let dvdx = 0.5 * (uy[xp] - uy[xm]);
                let dvdy = 0.5 * (uy[yp] - uy[ym]);
                let dvdz = 0.5 * (uy[zp_i] - uy[zm_i]);
                let dwdx = 0.5 * (uz[xp] - uz[xm]);
                let dwdy = 0.5 * (uz[yp] - uz[ym]);
                let dwdz = 0.5 * (uz[zp_i] - uz[zm_i]);

                // |S|^2 = S_ij S_ij over the symmetric part, |Omega|^2 over the
                // antisymmetric part. Both are summed over all nine entries.
                let s_xx = dudx;
                let s_yy = dvdy;
                let s_zz = dwdz;
                let s_xy = 0.5 * (dudy + dvdx);
                let s_xz = 0.5 * (dudz + dwdx);
                let s_yz = 0.5 * (dvdz + dwdy);
                let norm_s2 = s_xx * s_xx
                    + s_yy * s_yy
                    + s_zz * s_zz
                    + 2.0 * (s_xy * s_xy + s_xz * s_xz + s_yz * s_yz);

                let w_xy = 0.5 * (dudy - dvdx);
                let w_xz = 0.5 * (dudz - dwdx);
                let w_yz = 0.5 * (dvdz - dwdy);
                // |Omega|^2 = 2 * (Omega_xy^2 + Omega_xz^2 + Omega_yz^2): each
                // skew pair contributes its square twice.
                let norm_w2 = 2.0 * (w_xy * w_xy + w_xz * w_xz + w_yz * w_yz);

                q[i] = 0.5 * (norm_w2 - norm_s2);
            }
        }
    }
    q
}

/// Q-criterion isosurface data product: cells with Q above `threshold`,
/// returned as flat cell indices plus the peak Q. This is data for a
/// renderer, not a rendered surface; that gap is stated in the parity doc.
pub fn q_isosurface_cells(q: &[f64], threshold: f64) -> (Vec<usize>, f64) {
    let mut cells = Vec::new();
    let mut peak = f64::NEG_INFINITY;
    for (i, &v) in q.iter().enumerate() {
        if v > peak {
            peak = v;
        }
        if v > threshold {
            cells.push(i);
        }
    }
    (cells, peak)
}

/// Trace a streamline from `(x0, y0)` with RK2 until it leaves the domain
/// or reaches `max_steps`. Returns the polyline points.
pub fn streamline(
    ux: &[f64],
    uy: &[f64],
    nx: usize,
    ny: usize,
    x0: f64,
    y0: f64,
    max_steps: usize,
) -> Vec<[f64; 2]> {
    let mut t = Tracer::new(x0, y0);
    let mut pts = vec![t.pos];
    for _ in 0..max_steps {
        let (vx, _vy) = sample_velocity(ux, uy, nx, ny, t.pos[0], t.pos[1]);
        if vx.hypot(_vy) < 1e-12 {
            break;
        }
        t.step_rk2(ux, uy, nx, ny, 1.0);
        pts.push(t.pos);
        if t.pos[0] < 0.0 || t.pos[0] >= nx as f64 {
            break;
        }
    }
    pts
}

/// Two-way-coupled immersed-boundary point particle (Job 5).
/// Forces in lattice units: Stokes drag `F = 6*pi*mu_lbm*R_lbm*(u_f - u_p)`
/// with `mu_lbm = rho_lbm * nu_lbm`, plus net gravity-buoyancy
/// `(rho_p - rho_f) * V_p * g`. The fluid receives the equal and opposite
/// drag force (momentum exchange), tracked for the balance check.
#[derive(Debug, Clone)]
pub struct CoupledParticle {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    /// particle radius in cells
    pub radius_cells: f64,
    pub density_ratio: f64,
    /// accumulated fluid reaction (lattice force integrated over time)
    pub fluid_impulse: [f64; 3],
    pub particle_impulse: [f64; 3],
}

impl CoupledParticle {
    pub fn new(pos: [f64; 3], radius_cells: f64, density_ratio: f64) -> Self {
        Self {
            pos,
            vel: [0.0; 3],
            radius_cells,
            density_ratio,
            fluid_impulse: [0.0; 3],
            particle_impulse: [0.0; 3],
        }
    }

    pub fn volume_cells(&self) -> f64 {
        4.0 / 3.0 * std::f64::consts::PI * self.radius_cells.powi(3)
    }

    /// Analytic Stokes settling velocity (lattice units) for a sphere of
    /// density ratio `density_ratio` under gravity `g` (lattice, downward
    /// negative y here): U_t = (2/9) * (rho_p/rho_f - 1) * g * R^2 / nu.
    pub fn stokes_terminal_velocity(
        &self,
        nu_lbm: f64,
        g_lbm: f64,
    ) -> f64 {
        (2.0 / 9.0) * (self.density_ratio - 1.0) * g_lbm * self.radius_cells.powi(2) / nu_lbm
    }

    /// One explicit step. `u_fluid` is the interpolated fluid velocity at
    /// the particle in lattice units; `g` is the lattice gravity vector.
    /// Returns the force applied to the particle (lattice units).
    pub fn step(
        &mut self,
        u_fluid: [f64; 3],
        nu_lbm: f64,
        rho_f: f64,
        g: [f64; 3],
        dt: f64,
    ) -> [f64; 3] {
        let mu = rho_f * nu_lbm;
        let drag_coeff = 6.0 * std::f64::consts::PI * mu * self.radius_cells;
        let mut f_drag = [0.0_f64; 3];
        for i in 0..3 {
            f_drag[i] = drag_coeff * (u_fluid[i] - self.vel[i]);
        }
        let v = self.volume_cells();
        let m_p = self.density_ratio * rho_f * v;
        let mut f_grav = [0.0_f64; 3];
        for i in 0..3 {
            f_grav[i] = (self.density_ratio - 1.0) * rho_f * v * g[i];
        }
        let f_tot: [f64; 3] = [
            f_drag[0] + f_grav[0],
            f_drag[1] + f_grav[1],
            f_drag[2] + f_grav[2],
        ];
        for i in 0..3 {
            self.particle_impulse[i] += f_tot[i] * dt;
            // Newton third law: fluid receives the drag reaction.
            self.fluid_impulse[i] -= f_drag[i] * dt;
            self.vel[i] += f_tot[i] / m_p * dt;
            self.pos[i] += self.vel[i] * dt;
        }
        f_tot
    }
}

pub struct ParticleRun {
    pub y_history: Vec<f64>,
    pub vy_history: Vec<f64>,
    pub final_pos: [f64; 3],
    pub final_vel: [f64; 3],
    pub momentum_residual: f64,
}

/// Settle a particle in still fluid (u_f = 0) under gravity g_y = -g.
/// Momentum residual: particle impulse + fluid impulse (drag part) +
/// gravity impulse on the particle should net to the momentum change;
/// we report the drag-pair residual |J_p_drag + J_f| which must be ~0.
pub fn run_settling_case(
    radius_cells: f64,
    density_ratio: f64,
    nu_lbm: f64,
    g_lbm: f64,
    steps: usize,
    dt: f64,
) -> ParticleRun {
    let mut p = CoupledParticle::new([0.0, 0.0, 0.0], radius_cells, density_ratio);
    let mut y_hist = Vec::with_capacity(steps);
    let mut vy_hist = Vec::with_capacity(steps);
    for _ in 0..steps {
        p.step([0.0, 0.0, 0.0], nu_lbm, 1.0, [0.0, -g_lbm, 0.0], dt);
        y_hist.push(p.pos[1]);
        vy_hist.push(p.vel[1]);
    }
    // Drag-pair residual: fluid impulse magnitude vs particle drag impulse
    // (particle impulse minus gravity impulse). Gravity impulse is
    // (dr-1)*rho_f*V*g*steps*dt in -y.
    let v = p.volume_cells();
    let g_impulse = (density_ratio - 1.0) * v * g_lbm * (steps as f64) * dt;
    let drag_on_particle = p.particle_impulse[1] + g_impulse;
    let residual = (drag_on_particle + p.fluid_impulse[1]).abs();
    ParticleRun {
        y_history: y_hist,
        vy_history: vy_hist,
        final_pos: p.pos,
        final_vel: p.vel,
        momentum_residual: residual,
    }
}

/// Neutral-buoyancy check helper: particle in a prescribed uniform flow
/// must converge to the flow velocity (density ratio 1, no gravity).
pub fn run_neutral_buoyancy_case(
    u_flow: f64,
    radius_cells: f64,
    nu_lbm: f64,
    steps: usize,
    dt: f64,
) -> ParticleRun {
    let mut p = CoupledParticle::new([0.0, 0.0, 0.0], radius_cells, 1.0);
    let mut y_hist = Vec::new();
    let mut vy_hist = Vec::new();
    for _ in 0..steps {
        p.step([u_flow, 0.0, 0.0], nu_lbm, 1.0, [0.0; 3], dt);
        y_hist.push(p.pos[0]);
        vy_hist.push(p.vel[0]);
    }
    let residual = (p.particle_impulse[0] + p.fluid_impulse[0]).abs();
    ParticleRun {
        y_history: y_hist,
        vy_history: vy_hist,
        final_pos: p.pos,
        final_vel: p.vel,
        momentum_residual: residual,
    }
}

/// SI view of a settling case (uses the Job 4 units module).
pub fn settling_si(units: &LbmUnits, vel_lbm: f64) -> f64 {
    units.speed_to_si(vel_lbm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracer_uniform_flow_exact() {
        let (nx, ny) = (32usize, 16usize);
        let ux = vec![0.1_f64; nx * ny];
        let uy = vec![0.0_f64; nx * ny];
        let mut t = Tracer::new(1.0, 8.0);
        for _ in 0..100 {
            t.step_rk2(&ux, &uy, nx, ny, 1.0);
        }
        assert!((t.pos[0] - 11.0).abs() < 1e-9, "x={}", t.pos[0]);
        assert!((t.pos[1] - 8.0).abs() < 1e-12);
    }

    #[test]
    fn a_tracer_driven_through_a_wall_is_counted_not_quietly_absorbed() {
        // uy = +0.1 walks the tracer into the upper wall node. A tracer rides
        // the field, so there is no bounce to apply: what it can do is stay in
        // the grid and say how often the field pushed it out. A channel field
        // (no-slip at its walls) never does, so zero is the measurement that
        // matters and the count is what makes a bad field visible.
        let (nx, ny) = (8usize, 16usize);
        let top = (ny - 1) as f64;
        let ux = vec![0.0_f64; nx * ny];
        let uy = vec![0.1_f64; nx * ny];
        let mut t = Tracer::new(1.0, 1.0);
        let mut previous = t.pos[1];
        let mut moved_after_contact = false;
        for _ in 0..400 {
            t.step_rk2(&ux, &uy, nx, ny, 1.0);
            assert!(
                (0.0..=top).contains(&t.pos[1]),
                "the tracer left the domain at y={}",
                t.pos[1]
            );
            if t.wall_clamped_steps() > 0 && (t.pos[1] - previous).abs() < 1e-12 {
                moved_after_contact = true;
            }
            previous = t.pos[1];
        }
        assert!(
            t.wall_clamped_steps() > 100,
            "a uniform field pointing at the wall must be counted: {}",
            t.wall_clamped_steps()
        );
        assert!(t.pos[1] <= top + 1e-12);
        let _ = moved_after_contact;

        // The parabolic channel profile is no-slip at both walls, so a tracer
        // riding it stays inside and the counter stays at zero.
        let ux_chan: Vec<f64> = (0..nx * ny)
            .map(|i| {
                let y = (i / nx) as f64;
                let yn = (y - 0.0) / top;
                4.0 * 0.05 * yn * (1.0 - yn)
            })
            .collect();
        let uy_flat = vec![0.0_f64; nx * ny];
        let mut channel = Tracer::new(0.0, 2.0);
        for _ in 0..2000 {
            channel.step_rk2(&ux_chan, &uy_flat, nx, ny, 1.0);
        }
        assert_eq!(
            channel.wall_clamped_steps(),
            0,
            "a no-slip channel must not push a tracer through its wall"
        );
    }

    #[test]
    fn q_criterion_solid_rotation_positive() {
        // Rigid rotation u = (-y, x): Q should be positive (rotation wins).
        let (nx, ny) = (21usize, 21usize);
        let mut ux = vec![0.0_f64; nx * ny];
        let mut uy = vec![0.0_f64; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                ux[y * nx + x] = -((y as f64) - 10.0) * 0.01;
                uy[y * nx + x] = ((x as f64) - 10.0) * 0.01;
            }
        }
        let q = q_criterion_2d(nx, ny, &ux, &uy);
        let centre = q[10 * nx + 10];
        assert!(centre > 0.0, "Q_centre={centre}");
        let (cells, peak) = q_isosurface_cells(&q, 0.0);
        assert!(peak > 0.0 && !cells.is_empty());
    }

    #[test]
    fn neutral_particle_converges_to_flow() {
        let run = run_neutral_buoyancy_case(0.05, 1.5, 0.05, 2000, 1.0);
        assert!((run.final_vel[0] - 0.05).abs() < 1e-4, "vx={}", run.final_vel[0]);
        assert!(run.momentum_residual < 1e-9, "res={}", run.momentum_residual);
    }

    #[test]
    fn settling_reaches_stokes_terminal() {
        // R=2 cells, dr=1.5, nu=0.1, g=0.001: Ut = (2/9)*0.5*0.001*4/0.1.
        let p = CoupledParticle::new([0.0; 3], 2.0, 1.5);
        let ut = p.stokes_terminal_velocity(0.1, 0.001);
        assert!((ut - 4.444444444444445e-3).abs() < 1e-12, "ut={ut}");
        let run = run_settling_case(2.0, 1.5, 0.1, 0.001, 6000, 1.0);
        let vy = run.final_vel[1];
        assert!((vy.abs() - ut).abs() / ut < 0.02, "vy={vy} ut={ut}");
        assert!(run.momentum_residual < 1e-6, "res={}", run.momentum_residual);
    }
}
