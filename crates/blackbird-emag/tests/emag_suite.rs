//! Public-API depth tests for `blackbird-emag`.
//!
//! These sit beside the inline unit tests and exercise the crate the way a
//! caller does: a layered 2D magnetostatic solve against its piecewise
//! closed-form solution, the Maxwell-stress/Lorentz-force identity on the same
//! solve, the 3D scalar solver against a charged two-layer slab, the eddy
//! current scaling laws, and every refusal path naming its field or index.

use blackbird_emag::{
    EmagError, MU_0, eddy_current_skin_depth_and_loss, maxwell_stress_force_torque_2d,
    solve_magnetostatics_2d, solve_magnetostatics_3d_scalar,
};

/// Structured Tri3 mesh on `[0, x_max] x [0, height]` with `nx` columns.
fn slab_mesh(nx: usize, ny: usize, x_max: f64, height: f64) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
    let mut nodes = Vec::new();
    for iy in 0..=ny {
        let y = height * (iy as f64) / (ny as f64);
        for ix in 0..=nx {
            let x = x_max * (ix as f64) / (nx as f64);
            nodes.push([x, y]);
        }
    }
    let mut tris = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let n0 = iy * (nx + 1) + ix;
            let n1 = n0 + 1;
            let n2 = (iy + 1) * (nx + 1) + ix + 1;
            let n3 = (iy + 1) * (nx + 1) + ix;
            tris.push([n0, n1, n2]);
            tris.push([n0, n2, n3]);
        }
    }
    (nodes, tris)
}

#[test]
fn eddy_current_skin_depth_and_loss_follow_the_scaling_laws() {
    // Copper at 60 Hz: sigma = 5.96e7 S/m, mu_r = 1 -> delta = 8.42 mm.
    let (delta, p_base) =
        eddy_current_skin_depth_and_loss(60.0, 1.0, 5.96e7, 1.0, 5.0e-4).unwrap();
    let exact_delta =
        (2.0 / (2.0 * std::f64::consts::PI * 60.0 * MU_0 * 5.96e7)).sqrt();
    assert!(
        (delta - exact_delta).abs() / exact_delta < 1e-12,
        "delta {delta} vs analytic {exact_delta}"
    );
    assert!((delta - 8.42e-3).abs() < 1e-4, "copper 60 Hz delta {delta}");
    // Thin-lamination eddy loss formula: sigma (omega B t)^2 / 24.
    let omega = 2.0 * std::f64::consts::PI * 60.0;
    let exact_p = 5.96e7 * (omega * 1.0 * 5.0e-4_f64).powi(2) / 24.0;
    assert!(
        (p_base - exact_p).abs() / exact_p < 1e-12,
        "power {p_base} vs analytic {exact_p}"
    );

    // delta ~ f^-1/2, p ~ f^2 B^2 t^2 sigma, delta ~ (mu sigma)^-1/2.
    let (d_f, p_f) = eddy_current_skin_depth_and_loss(240.0, 1.0, 5.96e7, 1.0, 5.0e-4).unwrap();
    let (d_b, p_b) = eddy_current_skin_depth_and_loss(60.0, 1.0, 5.96e7, 2.0, 5.0e-4).unwrap();
    let (d_t, p_t) = eddy_current_skin_depth_and_loss(60.0, 1.0, 5.96e7, 1.0, 1.5e-3).unwrap();
    let (d_s, p_s) = eddy_current_skin_depth_and_loss(60.0, 1.0, 2.0 * 5.96e7, 1.0, 5.0e-4).unwrap();
    let (d_m, p_m) = eddy_current_skin_depth_and_loss(60.0, 100.0, 5.96e7, 1.0, 5.0e-4).unwrap();
    assert!((d_f - delta / 2.0).abs() / delta < 1e-12, "f x4 halves delta: {d_f}");
    assert!((p_f - 16.0 * p_base).abs() / p_f < 1e-12, "f x4 scales power x16: {p_f}");
    assert!((d_b - delta).abs() / delta < 1e-12, "B does not change delta");
    assert!((p_b - 4.0 * p_base).abs() / p_b < 1e-12, "B x2 scales power x4: {p_b}");
    assert!((d_t - delta).abs() / delta < 1e-12, "thickness does not change delta");
    assert!((p_t - 9.0 * p_base).abs() / p_t < 1e-12, "t x3 scales power x9: {p_t}");
    let s2 = 2.0_f64.sqrt();
    assert!((d_s - delta / s2).abs() / delta < 1e-12, "sigma x2 delta / sqrt2: {d_s}");
    assert!((p_s - 2.0 * p_base).abs() / p_s < 1e-12, "sigma x2 power x2: {p_s}");
    assert!((d_m - delta / 10.0).abs() / delta < 1e-12, "mu_r x100 delta / 10: {d_m}");
    assert!((p_m - p_base).abs() / p_m < 1e-12, "mu_r does not change thin-lamination power: {p_m}");

    // Iron at 50 Hz, mu_r = 1000, sigma = 1e7 S/m -> ~0.712 mm.
    let (d_iron, _) = eddy_current_skin_depth_and_loss(50.0, 1000.0, 1.0e7, 1.0, 0.35e-3).unwrap();
    assert!((d_iron - 7.12e-4).abs() < 5e-6, "iron 50 Hz delta {d_iron}");

    // Every field is validated and named.
    for bad in [
        ("freq_hz", (0.0, 1.0, 5.96e7, 1.0, 5e-4)),
        ("freq_hz", (f64::NAN, 1.0, 5.96e7, 1.0, 5e-4)),
        ("mu_rel", (60.0, -1.0, 5.96e7, 1.0, 5e-4)),
        ("sigma_s_m", (60.0, 1.0, 0.0, 1.0, 5e-4)),
        ("b_peak_t", (60.0, 1.0, 5.96e7, f64::INFINITY, 5e-4)),
        ("lamination_thickness_m", (60.0, 1.0, 5.96e7, 1.0, 0.0)),
    ] {
        let (field, (f, mu, s, b, t)) = bad;
        match eddy_current_skin_depth_and_loss(f, mu, s, b, t) {
            Err(EmagError::BadEddyInput { field: got, .. }) => assert_eq!(got, field),
            other => panic!("expected BadEddyInput({field}), got {other:?}"),
        }
    }
}

#[test]
fn two_layer_2d_slab_matches_the_piecewise_analytic_solution() {
    // -d/dx((1/mu) dA/dx) = J with A(0) = A(L) = 0. J fills [0, a];
    // mu_r = 4 on [a, L]. q = (1/mu) A' is continuous at a and q' = -J in
    // the left layer, so q = C + J(a - x) left, q = C right, and A(a) from
    // both sides fixes C = -mu1 J a^2 / 2 / (mu1 a + mu2 (L - a)).
    let (x_max, a, j0) = (0.2_f64, 0.05_f64, 1.0e6_f64);
    let height = x_max; // square domain: y-resolution matches x-resolution
    let mu1 = MU_0;
    let mu2 = MU_0 * 4.0;
    let c = -mu1 * j0 * a * a / 2.0 / (mu1 * a + mu2 * (x_max - a));
    let exact_a = |x: f64| -> f64 {
        if x <= a + 1e-12 {
            mu1 * (c * x + j0 * (a * x - 0.5 * x * x))
        } else {
            mu2 * c * (x - x_max)
        }
    };
    let scale = mu2 * c * (a - x_max);

    let solve_nx = |nx: usize| -> (f64, f64, f64, f64) {
        let (nodes, tris) = slab_mesh(nx, nx, x_max, height);
        let mut mu_rel = Vec::with_capacity(tris.len());
        let mut jz = Vec::with_capacity(tris.len());
        for t in &tris {
            let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
            if cx < a {
                mu_rel.push(1.0);
                jz.push(j0);
            } else {
                mu_rel.push(4.0);
                jz.push(0.0);
            }
        }
        let flags: Vec<bool> = nodes
            .iter()
            .map(|p| p[0].abs() < 1e-15 || (p[0] - x_max).abs() < 1e-15)
            .collect();
        let solved = solve_magnetostatics_2d(&nodes, &tris, &mu_rel, &jz, &flags).unwrap();
        let mut a_err = 0.0_f64;
        for (nid, node) in nodes.iter().enumerate() {
            a_err = a_err.max((solved.a_z_wb_m[nid] - exact_a(node[0])).abs());
        }
        let mut b_err = 0.0_f64;
        let mut bx_max = 0.0_f64;
        let mut b_scale = 0.0_f64;
        for (e, t) in tris.iter().enumerate() {
            let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
            let want_b = if cx < a {
                -mu1 * (c + j0 * (a - cx))
            } else {
                -mu2 * c
            };
            let [bx, by] = solved.b_field_tesla[e];
            // The y-constant exact field has Bx = 0; the one-cell-tall strip
            // with a diagonal triangle split is not mirror-symmetric in y, so
            // the discrete Bx is a small discretisation artefact, not zero.
            bx_max = bx_max.max(bx.abs());
            b_err = b_err.max((by - want_b).abs());
            b_scale = b_scale.max(want_b.abs());
        }
        let a_prime = |x: f64| -> f64 {
            if x <= a + 1e-12 {
                mu1 * (c + j0 * (a - x))
            } else {
                mu2 * c
            }
        };
        let integrand = |x: f64| -> f64 {
            let mu = if x <= a { mu1 } else { mu2 };
            0.5 * a_prime(x).powi(2) / mu
        };
        let e_left = (0..200)
            .map(|i| {
                let x = a * (i as f64 + 0.5) / 200.0;
                integrand(x) * (a / 200.0)
            })
            .sum::<f64>();
        let e_right = (0..200)
            .map(|i| {
                let x = a + (x_max - a) * (i as f64 + 0.5) / 200.0;
                integrand(x) * ((x_max - a) / 200.0)
            })
            .sum::<f64>();
        let e_exact = (e_left + e_right) * height;
        let e_err = (solved.stored_energy_j_m - e_exact).abs() / e_exact;
        (
            a_err / scale.abs(),
            b_err / b_scale,
            bx_max / b_scale,
            e_err,
        )
    };
    let (a20, b20, x20, e20) = solve_nx(20);
    let (a40, b40, x40, e40) = solve_nx(40);
    // Linear Tri3 approximating the quadratic exact A on element size h has
    // O(h^2) nodal error; the element-constant gradient B is only O(h) (and
    // the one-diagonal triangulation carries a spurious Bx of the same order);
    // the stored energy converges at O(h^2). Measured on the 40x40 square:
    // A 3.9e-3, By 2.0e-2, Bx 7.2e-3, E 2.6e-3 relative (from 1.3e-2, 4.2e-2,
    // 1.5e-2, 1.1e-2 at 20x20).
    assert!(a40 < a20 / 2.5, "A error must shrink with h: {a20:e} -> {a40:e}");
    assert!(b40 < b20 / 1.8, "By error must shrink with h: {b20:e} -> {b40:e}");
    assert!(x40 < x20 / 1.5, "Bx artefact must shrink with h: {x20:e} -> {x40:e}");
    assert!(e40 < e20 / 2.5, "energy error must shrink with h: {e20:e} -> {e40:e}");
    assert!(a40 < 5e-3, "A relative error at 40x40: {a40:e}");
    assert!(b40 < 2.2e-2, "By relative error at 40x40: {b40:e}");
    assert!(x40 < 8e-3, "Bx relative artefact at 40x40: {x40:e}");
    assert!(e40 < 3e-3, "energy relative error at 40x40: {e40:e}");
}
/// Structured Hex8 mesh of `nx` elements in x, one each in y and z.
/// Element node order matches the crate's `HEX_SIGNS`.
fn hex_slab(
    nx: usize,
    x_max: f64,
    width: f64,
    height: f64,
) -> (Vec<[f64; 3]>, Vec<[usize; 8]>) {
    let node_id = |ix: usize, iy: usize, iz: usize| (ix * 2 + iy) * 2 + iz;
    let mut nodes = Vec::new();
    for i in 0..=nx {
        let x = x_max * (i as f64) / (nx as f64);
        for iy in 0..2 {
            for iz in 0..2 {
                nodes.push([x, width * iy as f64, height * iz as f64]);
            }
        }
    }
    let signs = [
        [-1.0_f64, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let mut hexes = Vec::new();
    for e in 0..nx {
        let mut h = [0usize; 8];
        for i in 0..8 {
            let sg = signs[i];
            h[i] = node_id(
                e + (sg[0] > 0.0) as usize,
                (sg[1] > 0.0) as usize,
                (sg[2] > 0.0) as usize,
            );
        }
        hexes.push(h);
    }
    (nodes, hexes)
}

/// Piecewise-exact solution of `-d/dx(mu dPhi/dx) = rho` on `[0, L]` with
/// `Phi(0) = Phi(L) = 0`, `mu = MU_0 mu_r` in each layer, constant `rho`.
/// `div B = rho` gives `B(x) = B0 + rho x` (continuous across the interface,
/// since no surface current sits there and B is normal to it), `B = -mu
/// grad Phi`, and `int H dx = 0` fixes `B0`. Returns `(B0, mu1, mu2)`.
fn charged_slab_exact(l: f64, a: f64, mu_r1: f64, mu_r2: f64, rho: f64) -> (f64, f64, f64) {
    let mu1 = MU_0 * mu_r1;
    let mu2 = MU_0 * mu_r2;
    let resistance = a / mu1 + (l - a) / mu2;
    let source = a * a / (2.0 * mu1) + (l * l - a * a) / (2.0 * mu2);
    (-rho * source / resistance, mu1, mu2)
}

fn charged_slab_phi(x: f64, _l: f64, a: f64, b0: f64, mu1: f64, mu2: f64, rho: f64) -> f64 {
    let b_integral_0_a = b0 * a + 0.5 * rho * a * a;
    if x <= a + 1e-12 {
        -(b0 * x + 0.5 * rho * x * x) / mu1
    } else {
        -b_integral_0_a / mu1 - ((b0 * (x - a) + 0.5 * rho * (x * x - a * a)) / mu2)
    }
}

#[test]
fn maxwell_stress_force_matches_the_integrated_lorentz_force_and_scales_as_j_squared() {
    // A current block centred in a uniform-mu square domain. The total
    // electromagnetic force on the conductor is the volume integral of J x B
    // over it, and a closed contour around it in the current-free region must
    // give the same force through the Maxwell stress tensor.
    let (x_max, height, nx, ny) = (0.2_f64, 0.2_f64, 40usize, 40usize);
    let (nodes, tris) = slab_mesh(nx, ny, x_max, height);
    let mu = vec![1.0; tris.len()];
    let flags: Vec<bool> = nodes
        .iter()
        .map(|p| {
            p[0].abs() < 1e-15
                || (p[0] - x_max).abs() < 1e-15
                || p[1].abs() < 1e-15
                || (p[1] - height).abs() < 1e-15
        })
        .collect();
    let in_conductor =
        |x: f64, y: f64| (0.06..0.14).contains(&x) && (0.06..0.14).contains(&y);
    let solve = |j_scale: f64| {
        let jz: Vec<f64> = tris
            .iter()
            .map(|t| {
                let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
                let cy = t.iter().map(|&i| nodes[i][1]).sum::<f64>() / 3.0;
                if in_conductor(cx, cy) {
                    1.0e6 * j_scale
                } else {
                    0.0
                }
            })
            .collect();
        solve_magnetostatics_2d(&nodes, &tris, &mu, &jz, &flags).unwrap()
    };
    let solved = solve(1.0);
    let (total_x, total_y) = tris
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
            let cy = t.iter().map(|&i| nodes[i][1]).sum::<f64>() / 3.0;
            in_conductor(cx, cy)
        })
        .fold((0.0, 0.0), |(fx, fy), (e, _)| {
            (
                fx + solved.lorentz_force_n_m[e][0],
                fy + solved.lorentz_force_n_m[e][1],
            )
        });

    // A dense contour along mesh-node lines so the piecewise-constant element
    // field is integrated over every triangle it crosses.
    let (c0, c1, sub) = (0.02_f64, 0.18_f64, 32usize);
    let mut contour = Vec::new();
    for i in 0..sub {
        let t = c0 + (c1 - c0) * i as f64 / sub as f64;
        contour.push([t, c0]);
    }
    for i in 0..sub {
        let t = c0 + (c1 - c0) * i as f64 / sub as f64;
        contour.push([c1, t]);
    }
    for i in 0..sub {
        let t = c1 - (c1 - c0) * i as f64 / sub as f64;
        contour.push([t, c1]);
    }
    for i in 0..sub {
        let t = c1 - (c1 - c0) * i as f64 / sub as f64;
        contour.push([c0, t]);
    }
    let ft = maxwell_stress_force_torque_2d(
        &nodes,
        &tris,
        &mu,
        &solved.b_field_tesla,
        &contour,
        [0.1, 0.1],
    )
    .unwrap();

    // A centred uniform block exerts no net self-force (Newton's third law;
    // the Lorentz sum is zero to rounding), and by symmetry the stress
    // integral around it must vanish too.
    assert!(
        total_x.abs() <= 1e-9 && total_y.abs() <= 1e-9,
        "self-force of a centred symmetric block: ({total_x}, {total_y})"
    );
    let b_scale = solved.max_b_tesla.max(1e-30);
    let f_scale = 1.0e6 * b_scale * 0.08 * 0.08;
    assert!(
        ft.force_n_m[0].abs() <= 0.05 * f_scale && ft.force_n_m[1].abs() <= 0.05 * f_scale,
        "stress force of a centred block must vanish: {:?} (scale {f_scale})",
        ft.force_n_m
    );
    assert!(
        ft.torque_nm_per_m.abs() <= 0.05 * f_scale * 0.1,
        "symmetry: no torque about the centre: {}",
        ft.torque_nm_per_m
    );

    // A block off-centre near the left wall: the wall image pulls it, so the
    // Lorentz force is non-zero and must equal the Maxwell stress on the same
    // contour surrounding it (still in the current-free shell).
    let off_left = |x: f64| (0.03..0.07).contains(&x);
    let solve_off = |j_scale: f64| {
        let jz: Vec<f64> = tris
            .iter()
            .map(|t| {
                let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
                let cy = t.iter().map(|&i| nodes[i][1]).sum::<f64>() / 3.0;
                if off_left(cx) && (0.06..0.14).contains(&cy) {
                    1.0e6 * j_scale
                } else {
                    0.0
                }
            })
            .collect();
        solve_magnetostatics_2d(&nodes, &tris, &mu, &jz, &flags).unwrap()
    };
    let off = solve_off(1.0);
    let (off_x, off_y) = tris
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            let cx = t.iter().map(|&i| nodes[i][0]).sum::<f64>() / 3.0;
            let cy = t.iter().map(|&i| nodes[i][1]).sum::<f64>() / 3.0;
            off_left(cx) && (0.06..0.14).contains(&cy)
        })
        .fold((0.0, 0.0), |(fx, fy), (e, _)| {
            (
                fx + off.lorentz_force_n_m[e][0],
                fy + off.lorentz_force_n_m[e][1],
            )
        });
    assert!(
        off_x.abs() > 1e-6,
        "an off-centre block beside a wall must feel a net force: ({off_x}, {off_y})"
    );
    let ft_off = maxwell_stress_force_torque_2d(
        &nodes,
        &tris,
        &mu,
        &off.b_field_tesla,
        &contour,
        [0.05, 0.1],
    )
    .unwrap();
    assert!(
        (ft_off.force_n_m[0] - off_x).abs() <= 0.05 * off_x.abs()
            && (ft_off.force_n_m[1] - off_y).abs() <= 0.05 * off_x.abs(),
        "off-centre stress {:?} vs Lorentz ({off_x}, {off_y})",
        ft_off.force_n_m
    );

    // Scaling J by 2 doubles B, so the stress force must be 4x (the problem
    // is linear, so the ratio is exact to solver precision).
    let doubled = solve_off(2.0);
    let ft2 = maxwell_stress_force_torque_2d(
        &nodes,
        &tris,
        &mu,
        &doubled.b_field_tesla,
        &contour,
        [0.05, 0.1],
    )
    .unwrap();
    assert!(
        (ft2.force_n_m[0] - 4.0 * ft_off.force_n_m[0]).abs()
            <= 1e-9 * ft2.force_n_m[0].abs(),
        "stress force must scale as J^2: {} vs 4 x {}",
        ft2.force_n_m[0],
        ft_off.force_n_m[0]
    );

    // Reversing the current leaves J x B unchanged; the Maxwell stress sees
    // B^2, so it must be identical.
    let reversed = solve_off(-1.0);
    let ft_rev = maxwell_stress_force_torque_2d(
        &nodes,
        &tris,
        &mu,
        &reversed.b_field_tesla,
        &contour,
        [0.05, 0.1],
    )
    .unwrap();
    assert!(
        (ft_rev.force_n_m[0] - ft_off.force_n_m[0]).abs()
            <= 1e-9 * ft_off.force_n_m[0].abs(),
        "reversing J leaves the stress force unchanged: {} vs {}",
        ft_rev.force_n_m[0],
        ft_off.force_n_m[0]
    );
}

#[test]
fn three_dimensional_charged_slab_matches_analytic_and_converges() {
    let (l, a, w, h) = (1.0_f64, 0.4_f64, 0.05_f64, 0.04_f64);
    let rho = 1.0e-6_f64;
    let (b0, mu1, mu2) = charged_slab_exact(l, a, 1.0, 2.0, rho);

    let solve_nx = |nx: usize| {
        let (nodes, hexes) = hex_slab(nx, l, w, h);
        let mut mu_rel = Vec::with_capacity(nx);
        let mut rho_vec = Vec::with_capacity(nx);
        for e in 0..nx {
            let cx = (e as f64 + 0.5) * l / nx as f64;
            mu_rel.push(if cx < a { 1.0 } else { 2.0 });
            rho_vec.push(rho);
        }
        let n = nodes.len();
        let mut dirichlet = vec![false; n];
        let values = vec![0.0_f64; n];
        for (nid, node) in nodes.iter().enumerate() {
            if node[0].abs() < 1e-15 || (node[0] - l).abs() < 1e-15 {
                dirichlet[nid] = true;
            }
        }
        let res = solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_rel, &rho_vec, &dirichlet, &values)
            .unwrap();
        (nodes, hexes, res)
    };

    // B at the centroid of each element and Phi at every node converge at
    // second order to the exact piecewise-quadratic solution as the mesh
    // refines.
    let error_at = |nx: usize| -> (f64, f64) {
        let (nodes, hexes, res) = solve_nx(nx);
        let mut phi_err = 0.0_f64;
        for (nid, node) in nodes.iter().enumerate() {
            let want = charged_slab_phi(node[0], l, a, b0, mu1, mu2, rho);
            phi_err = phi_err.max((res.phi_a[nid] - want).abs());
        }
        let mut b_err = 0.0_f64;
        for (e, hx) in hexes.iter().enumerate() {
            let cx = hx.iter().map(|&i| nodes[i][0]).sum::<f64>() / 8.0;
            let want = b0 + rho * cx;
            b_err = b_err.max((res.b_field_tesla[e][0] - want).abs());
            assert!(res.b_field_tesla[e][1].abs() < 1e-12);
            assert!(res.b_field_tesla[e][2].abs() < 1e-12);
        }
        (phi_err, b_err)
    };
    let (phi20, b20) = error_at(20);
    let (phi40, b40) = error_at(40);
    // A 1-D quadratic potential varying only in x: P1/Hex8 is nodally exact,
    // and its element gradient equals the exact linear B at the element
    // centroid. Anything above rounding means the assembly or the mu
    // interface condition is wrong.
    let phi_scale = rho * l * l / MU_0;
    let b_scale = b0.abs() + rho * l;
    for (phi_err, b_err) in [(phi20, b20), (phi40, b40)] {
        assert!(
            phi_err <= 1e-10 * phi_scale,
            "Phi nodal error {phi_err:e} vs scale {phi_scale:e}"
        );
        assert!(
            b_err <= 1e-10 * b_scale,
            "B centroid error {b_err:e} vs scale {b_scale:e}"
        );
    }

    // Stored energy agrees with the exact field energy 1/2 int B^2/mu dV,
    // converging at second order (P1 energy error is O(h^2)).
    let energy_err = |nx: usize| -> f64 {
        let (_, _, res) = solve_nx(nx);
        let area = w * h;
        let integral = |x0: f64, x1: f64| -> f64 {
            // int (b0 + rho x)^2 dx = [b0^2 x + b0 rho x^2 + rho^2 x^3/3]
            let f = |x: f64| b0 * b0 * x + b0 * rho * x * x + rho * rho * x * x * x / 3.0;
            f(x1) - f(x0)
        };
        let e_exact = 0.5 * (integral(0.0, a) / mu1 + integral(a, l) / mu2) * area;
        let rel = (res.stored_energy_j - e_exact).abs() / e_exact;
        assert!(
            (res.max_b_tesla
                - res.b_field_tesla
                    .iter()
                    .map(|b| b[0].hypot(b[1]).hypot(b[2]))
                    .fold(0.0_f64, f64::max))
            .abs()
                < 1e-12
        );
        rel
    };
    let e20 = energy_err(20);
    let e40 = energy_err(40);
    assert!(e40 < e20 / 2.5, "energy error must fall with h: {e20:e} -> {e40:e}");
    assert!(e40 < 2e-3, "energy relative error at nx=40: {e40:e}");
}

#[test]
fn three_dimensional_inputs_are_refused_by_name() {
    let (nodes, hexes) = hex_slab(2, 1.0, 0.1, 0.1);
    let n = nodes.len();
    let d_ok: Vec<bool> = nodes.iter().map(|p| p[0] < 1e-12 || (p[0] - 1.0).abs() < 1e-12).collect();
    let v_ok = vec![0.0_f64; n];
    let mu_ok = vec![1.0_f64; hexes.len()];
    let rho_ok = vec![1.0e-6_f64; hexes.len()];

    // Boundary notes: an all-natural domain is singular and must refuse.
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok, &rho_ok, &vec![false; n], &v_ok),
        Err(EmagError::NoDirichletNode)
    ));
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok, &rho_ok, &d_ok[..n - 1], &v_ok),
        Err(EmagError::DirichletFlagMismatch { .. })
    ));
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok, &rho_ok, &d_ok, &v_ok[..n - 1]),
        Err(EmagError::DirichletValueMismatch { .. })
    ));
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&[], &hexes, &mu_ok, &rho_ok, &d_ok, &v_ok),
        Err(EmagError::EmptyMesh)
    ));
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &[], &mu_ok, &rho_ok, &d_ok, &v_ok),
        Err(EmagError::EmptyMesh)
    ));

    // Per-element arrays must have one entry per hex.
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok[..1], &rho_ok, &d_ok, &v_ok),
        Err(EmagError::PerElementLengthMismatch { field: "mu_rel", .. })
    ));
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok, &rho_ok[..1], &d_ok, &v_ok),
        Err(EmagError::PerElementLengthMismatch { field: "rho_m_a_m2", .. })
    ));

    // Non-physical or non-finite values are refused by field/element.
    let mut mu_bad = mu_ok.clone();
    mu_bad[1] = f64::NAN;
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_bad, &rho_ok, &d_ok, &v_ok),
        Err(EmagError::BadRelativePermeability(1, _))
    ));
    let mut rho_bad = rho_ok.clone();
    rho_bad[0] = f64::INFINITY;
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok, &rho_bad, &d_ok, &v_ok),
        Err(EmagError::BadEddyInput { field: "rho_m_a_m2", .. })
    ));
    let mut v_bad = v_ok.clone();
    let boundary = d_ok.iter().position(|&b| b).unwrap();
    v_bad[boundary] = f64::NAN;
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hexes, &mu_ok, &rho_ok, &d_ok, &v_bad),
        Err(EmagError::BadEddyInput { field: "dirichlet_values", .. })
    ));

    // Out-of-range node index and a collapsed hex are refused, not panicking.
    let mut hex_bad = hexes.clone();
    hex_bad[0][3] = 9_999;
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &hex_bad, &mu_ok, &rho_ok, &d_ok, &v_ok),
        Err(EmagError::HexNodeIndexOutOfRange { .. })
    ));
    let mut collapsed = hexes.clone();
    collapsed[0][7] = collapsed[0][0];
    assert!(matches!(
        solve_magnetostatics_3d_scalar(&nodes, &collapsed, &mu_ok, &rho_ok, &d_ok, &v_ok),
        Err(EmagError::DegenerateHexElement(0))
    ));
}

#[test]
fn solver_and_maxwell_stress_refuse_bad_mesh_and_contour_inputs_by_name() {
    // A doomed contour used to panic on an out-of-range triangle node id, and
    // a non-finite node/current was reported as a singular matrix instead of
    // naming the field. Collinear and bowtie contours used to be integrated
    // with an arbitrary winding.
    let (nx, x_max) = (4usize, 0.2_f64);
    let (nodes, tris) = slab_mesh(nx, nx, x_max, x_max);
    let mu = vec![1.0_f64; tris.len()];
    let b = vec![[0.1_f64, 0.0]; tris.len()];
    let flags: Vec<bool> = nodes
        .iter()
        .map(|p| p[0].abs() < 1e-15 || (p[0] - x_max).abs() < 1e-15)
        .collect();
    let jz = vec![0.0_f64; tris.len()];
    let inside = [[0.03, 0.03], [0.17, 0.03], [0.17, 0.17], [0.03, 0.17]];

    // A valid contour on the mesh integrates (the positive control).
    assert!(maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &inside, [0.1, 0.1]).is_ok());

    // Out-of-range triangle node id: refused by name, never an index panic.
    let mut tris_bad = tris.clone();
    tris_bad[0][1] = 9_999;
    let err =
        maxwell_stress_force_torque_2d(&nodes, &tris_bad, &mu, &b, &inside, [0.1, 0.1])
            .unwrap_err();
    assert!(matches!(err, EmagError::NodeIndexOutOfRange { .. }), "{err}");

    // Non-finite torque reference point.
    let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &inside, [f64::NAN, 0.1])
        .unwrap_err();
    assert!(matches!(err, EmagError::BadAboutPoint(_, _)), "{err}");

    // Self-intersecting bowtie: zero signed area, undefined outward normal.
    let bowtie = [[0.03, 0.03], [0.17, 0.17], [0.17, 0.03], [0.03, 0.17]];
    let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &bowtie, [0.1, 0.1])
        .unwrap_err();
    assert!(matches!(err, EmagError::ZeroAreaContour { .. }), "{err}");

    // Collinear corners.
    let line = [[0.03, 0.05], [0.10, 0.05], [0.17, 0.05]];
    let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b, &line, [0.1, 0.1])
        .unwrap_err();
    assert!(matches!(err, EmagError::ZeroAreaContour { .. }), "{err}");

    // Non-finite per-element field, and a bad permeability in an unsampled
    // element, are refused before integration.
    let mut b_bad = b.clone();
    b_bad[0][1] = f64::INFINITY;
    let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu, &b_bad, &inside, [0.1, 0.1])
        .unwrap_err();
    assert!(
        matches!(err, EmagError::NonFiniteInput { field: "b_field_tesla", index: 0, .. }),
        "{err}"
    );
    let mut mu_bad = mu.clone();
    mu_bad[0] = -1.0;
    let err = maxwell_stress_force_torque_2d(&nodes, &tris, &mu_bad, &b, &inside, [0.1, 0.1])
        .unwrap_err();
    assert!(matches!(err, EmagError::BadRelativePermeability(0, _)), "{err}");

    // The 2D solver names a non-finite node and a non-finite current instead
    // of reporting a singular system.
    let mut nodes_bad = nodes.clone();
    nodes_bad[3][1] = f64::NAN;
    let err = solve_magnetostatics_2d(&nodes_bad, &tris, &mu, &jz, &flags).unwrap_err();
    assert!(
        matches!(err, EmagError::NonFiniteInput { field: "nodes y", index: 3, .. }),
        "{err}"
    );
    let mut jz_bad = jz.clone();
    jz_bad[2] = f64::NAN;
    let err = solve_magnetostatics_2d(&nodes, &tris, &mu, &jz_bad, &flags).unwrap_err();
    assert!(
        matches!(err, EmagError::NonFiniteInput { field: "jz_a_m2", index: 2, .. }),
        "{err}"
    );

    // The 3D solver names a non-finite node coordinate too.
    let (nodes3, hexes) = hex_slab(1, 1.0, 0.1, 0.1);
    let n = nodes3.len();
    let mut nodes3_bad = nodes3;
    nodes3_bad[0][2] = f64::NAN;
    let d: Vec<bool> = (0..n).map(|i| i < 4 || i >= n - 4).collect();
    let err = solve_magnetostatics_3d_scalar(
        &nodes3_bad,
        &hexes,
        &vec![1.0; hexes.len()],
        &vec![0.0; hexes.len()],
        &d,
        &vec![0.0; n],
    )
    .unwrap_err();
    assert!(
        matches!(err, EmagError::NonFiniteInput { field: "nodes z", index: 0, .. }),
        "{err}"
    );
}