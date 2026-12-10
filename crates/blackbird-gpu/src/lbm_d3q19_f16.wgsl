// Clean-room D3Q19 SRT/TRT LBM compute shader with FP16 storage + FP32 arithmetic
// Single-buffer in-place Esoteric-Pull streaming (Lehmann 2022, Computation 10(6):92).
// Requires SHADER_F16. Storage split into f_lo (q=0..9) and f_hi (q=10..18)
// so each binding stays well below max_storage_buffer_binding_size at 384^3.
// FP16 scheme (Job 2): FP16S-style range-shifted storage in public LBM
// literature - stored value is (f - w_q), decoded as f16 + w_q, so stored
// deviations sit near zero where FP16 spacing is finest. Hardware convert
// via WGSL f16 casts; all arithmetic stays FP32. No custom FP16C format:
// the shifted scheme passes the accuracy gate (see docs/FLUIDX3D_PARITY.md).
// Collision mode 1 = TRT per Ginzburg et al. (public literature).
// Job 3 mirrors lbm_d3q19.wgsl: flags 5/6 inlet/outlet, Guo volume force,
// Smagorinsky-Lilly effective rates (magic parameter kept under LES).
enable f16;

struct LbmParams {
    nx: u32,
    ny: u32,
    nz: u32,
    step_parity: u32,
    omega: f32,
    body_fx: f32,
    u_lid: f32,
    omega_minus: f32,
    collision_mode: u32,
    init_mode: u32,
    u_inlet: f32,
    rho_outlet: f32,
    cs_smag: f32,
    couple_on: u32,
    couple_idx: u32,
    couple_fx: f32,
    couple_fy: f32,
    couple_fz: f32,
};

@group(0) @binding(0) var<uniform> params: LbmParams;
@group(0) @binding(1) var<storage, read_write> f_lo: array<f16>; // q = 0..9
@group(0) @binding(2) var<storage, read_write> f_hi: array<f16>; // q = 10..18
@group(0) @binding(3) var<storage, read_write> flags: array<u32>; // 0=fluid, 1=wall, 2=moving_lid

const CX: array<i32, 19> = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const CY: array<i32, 19> = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1);
const CZ: array<i32, 19> = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1);
const W: array<f32, 19> = array<f32, 19>(
    0.33333334,
    0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556,
    0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778
);

fn load_f(q: u32, idx: u32, n_cells: u32) -> f32 {
    // Decode shifted FP16 storage: f = stored + w_q (shift by rest weight).
    if (q < 10u) {
        return f32(f_lo[q * n_cells + idx]) + W[q];
    } else {
        return f32(f_hi[(q - 10u) * n_cells + idx]) + W[q];
    }
}

fn store_f(q: u32, idx: u32, n_cells: u32, val: f32) {
    if (q < 10u) {
        f_lo[q * n_cells + idx] = f16(val - W[q]);
    } else {
        f_hi[(q - 10u) * n_cells + idx] = f16(val - W[q]);
    }
}

@compute @workgroup_size(128)
fn init_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n_cells = params.nx * params.ny * params.nz;
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= n_cells) {
        return;
    }
    if (params.init_mode == 0u) {
        let y = (idx / params.nx) % params.ny;
        var fl: u32 = 0u;
        if (y == 0u) {
            fl = 1u;
        } else if (y == params.ny - 1u) {
            fl = 2u;
        }
        flags[idx] = fl;
    }
    if (params.init_mode == 2u) {
        return; // Job 8 restore: host-uploaded state is already in place
    }
    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        store_f(q, idx, n_cells, W[q]);
    }
}

@compute @workgroup_size(128)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n_cells = params.nx * params.ny * params.nz;
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= n_cells) {
        return;
    }

    let flag = flags[idx];
    if (flag == 1u || flag == 2u) {
        return;
    }

    let x = i32(idx % params.nx);
    let y = i32((idx / params.nx) % params.ny);
    let z = i32(idx / (params.nx * params.ny));
    let even = (params.step_parity == 0u);

    var f_loc: array<f32, 19>;
    var nb_arr: array<u32, 9>;

    // q = 0 (rest particle, always local)
    f_loc[0] = load_f(0u, idx, n_cells);

    // 9 opposite direction pairs: (1,2), (3,4), ..., (17,18)
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;
        let nx_i = (x + CX[q_pos] + i32(params.nx)) % i32(params.nx);
        let ny_i = clamp(y + CY[q_pos], 0, i32(params.ny) - 1);
        let nz_i = (z + CZ[q_pos] + i32(params.nz)) % i32(params.nz);
        let nb = u32(nz_i) * params.nx * params.ny + u32(ny_i) * params.nx + u32(nx_i);
        nb_arr[p] = nb;

        if (even) {
            f_loc[q_pos] = load_f(q_pos, idx, n_cells);
            f_loc[q_neg] = load_f(q_neg, nb, n_cells);
        } else {
            f_loc[q_pos] = load_f(q_neg, idx, n_cells);
            f_loc[q_neg] = load_f(q_pos, nb, n_cells);
        }
    }

    // Bounce-back / moving lid adjustment on solid neighbors
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;
        let nb = nb_arr[p];
        let nb_flag = flags[nb];
        if (nb_flag == 1u) {
            f_loc[q_neg] = f_loc[q_pos];
        } else if (nb_flag == 2u) {
            f_loc[q_neg] = f_loc[q_pos] + 6.0 * W[q_neg] * f32(CX[q_neg]) * params.u_lid;
        }
    }

    var rho: f32 = f_loc[0];
    var ux: f32 = 0.0;
    var uy: f32 = 0.0;
    var uz: f32 = 0.0;
    for (var q: u32 = 1u; q < 19u; q = q + 1u) {
        let fq = f_loc[q];
        rho = rho + fq;
        ux = ux + fq * f32(CX[q]);
        uy = uy + fq * f32(CY[q]);
        uz = uz + fq * f32(CZ[q]);
    }

    let inv_rho = 1.0 / max(rho, 1e-4);
    ux = ux * inv_rho + 0.5 * params.body_fx * inv_rho;
    uy = uy * inv_rho;
    uz = uz * inv_rho;
    // Job 5 coupling (original): Guo-form local force at one cell only.



    var rho_eff = rho;
    if (flag == 5u) {
        ux = params.u_inlet;
        uy = 0.0;
        uz = 0.0;
    } else if (flag == 6u) {
        rho_eff = params.rho_outlet;
    }
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    // Hot bench path (cs_smag == 0, no force, no inlet/outlet cells) keeps
    // the original per-pair feq form; feq_arr is built only under LES.
    var feq_arr: array<f32, 19>;
    var has_feq_arr = false;
    if (params.cs_smag > 0.0) {
        has_feq_arr = true;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let cu_q = f32(CX[q]) * ux + f32(CY[q]) * uy + f32(CZ[q]) * uz;
            feq_arr[q] = W[q] * rho_eff * (1.0 + 3.0 * cu_q + 4.5 * cu_q * cu_q - uu);
        }
    }

    var omega_p_eff = params.omega;
    var omega_m_eff = params.omega_minus;
    if (has_feq_arr) {
        var pi_sq = 0.0;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let fneq = f_loc[q] - feq_arr[q];
            pi_sq = pi_sq + fneq * fneq;
        }
        let tau0 = 1.0 / max(params.omega, 0.1);
        let q_mag = sqrt(max(pi_sq, 0.0));
        let tau_sgs = 0.5 * (sqrt(tau0 * tau0 + 18.0 * params.cs_smag * params.cs_smag * q_mag / max(rho_eff, 1e-4)) - tau0);
        let tau_eff = max(tau0 + tau_sgs, 0.505);
        omega_p_eff = 1.0 / tau_eff;
        if (params.collision_mode == 1u) {
            let tau_minus_eff = 0.1875 / max(tau_eff - 0.5, 1e-4) + 0.5;
            omega_m_eff = 1.0 / tau_minus_eff;
        }
    }
    let ft_coeff = (1.0 - 0.5 * omega_p_eff) * 3.0 * params.body_fx;

    var feq0 = W[0] * rho_eff * (1.0 - uu);
    if (has_feq_arr) {
        feq0 = feq_arr[0];
    }
    store_f(0u, idx, n_cells, f_loc[0] - omega_p_eff * (f_loc[0] - feq0));

    // Collide & Esoteric-Pull store for 9 pairs
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;

        var feq_pos = feq_arr[q_pos];
        var feq_neg = feq_arr[q_neg];
        if (!has_feq_arr) {
            let cu_p = f32(CX[q_pos]) * ux + f32(CY[q_pos]) * uy + f32(CZ[q_pos]) * uz;
            feq_pos = W[q_pos] * rho_eff * (1.0 + 3.0 * cu_p + 4.5 * cu_p * cu_p - uu);
            feq_neg = W[q_neg] * rho_eff * (1.0 - 3.0 * cu_p + 4.5 * cu_p * cu_p - uu);
        }
        var ft_pos = ft_coeff * W[q_pos] * f32(CX[q_pos]);
        var ft_neg = ft_coeff * W[q_neg] * f32(CX[q_neg]);

        var f_star_pos: f32;
        var f_star_neg: f32;
        if (params.collision_mode == 1u) {
            let f_sym = 0.5 * (f_loc[q_pos] + f_loc[q_neg]);
            let f_anti = 0.5 * (f_loc[q_pos] - f_loc[q_neg]);
            let e_sym = 0.5 * (feq_pos + feq_neg);
            let e_anti = 0.5 * (feq_pos - feq_neg);
            let d_sym = omega_p_eff * (f_sym - e_sym);
            let d_anti = omega_m_eff * (f_anti - e_anti);
            f_star_pos = f_loc[q_pos] - d_sym - d_anti + ft_pos;
            f_star_neg = f_loc[q_neg] - d_sym + d_anti + ft_neg;
        } else {
            f_star_pos = f_loc[q_pos] - omega_p_eff * (f_loc[q_pos] - feq_pos) + ft_pos;
            f_star_neg = f_loc[q_neg] - omega_p_eff * (f_loc[q_neg] - feq_neg) + ft_neg;
        }

        let nb = nb_arr[p];
        if (even) {
            store_f(q_neg, nb, n_cells, f_star_pos);
            store_f(q_pos, idx, n_cells, f_star_neg);
        } else {
            store_f(q_pos, nb, n_cells, f_star_pos);
            store_f(q_neg, idx, n_cells, f_star_neg);
        }
    }
}

@compute @workgroup_size(128)
fn main_coupled(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let use_couple = params.couple_on == 1u && (gid.x + gid.y * nwg.x * 128u) == params.couple_idx;
    let n_cells = params.nx * params.ny * params.nz;
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= n_cells) {
        return;
    }

    let flag = flags[idx];
    if (flag == 1u || flag == 2u) {
        return;
    }

    let x = i32(idx % params.nx);
    let y = i32((idx / params.nx) % params.ny);
    let z = i32(idx / (params.nx * params.ny));
    let even = (params.step_parity == 0u);

    var f_loc: array<f32, 19>;
    var nb_arr: array<u32, 9>;

    // q = 0 (rest particle, always local)
    f_loc[0] = load_f(0u, idx, n_cells);

    // 9 opposite direction pairs: (1,2), (3,4), ..., (17,18)
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;
        let nx_i = (x + CX[q_pos] + i32(params.nx)) % i32(params.nx);
        let ny_i = clamp(y + CY[q_pos], 0, i32(params.ny) - 1);
        let nz_i = (z + CZ[q_pos] + i32(params.nz)) % i32(params.nz);
        let nb = u32(nz_i) * params.nx * params.ny + u32(ny_i) * params.nx + u32(nx_i);
        nb_arr[p] = nb;

        if (even) {
            f_loc[q_pos] = load_f(q_pos, idx, n_cells);
            f_loc[q_neg] = load_f(q_neg, nb, n_cells);
        } else {
            f_loc[q_pos] = load_f(q_neg, idx, n_cells);
            f_loc[q_neg] = load_f(q_pos, nb, n_cells);
        }
    }

    // Bounce-back / moving lid adjustment on solid neighbors
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;
        let nb = nb_arr[p];
        let nb_flag = flags[nb];
        if (nb_flag == 1u) {
            f_loc[q_neg] = f_loc[q_pos];
        } else if (nb_flag == 2u) {
            f_loc[q_neg] = f_loc[q_pos] + 6.0 * W[q_neg] * f32(CX[q_neg]) * params.u_lid;
        }
    }

    var rho: f32 = f_loc[0];
    var ux: f32 = 0.0;
    var uy: f32 = 0.0;
    var uz: f32 = 0.0;
    for (var q: u32 = 1u; q < 19u; q = q + 1u) {
        let fq = f_loc[q];
        rho = rho + fq;
        ux = ux + fq * f32(CX[q]);
        uy = uy + fq * f32(CY[q]);
        uz = uz + fq * f32(CZ[q]);
    }

    let inv_rho = 1.0 / max(rho, 1e-4);
    ux = ux * inv_rho + 0.5 * params.body_fx * inv_rho;
    uy = uy * inv_rho;
    uz = uz * inv_rho;
    // Job 5 coupling (original): Guo-form local force at one cell only.
    var cfx = 0.0;
    var cfy = 0.0;
    var cfz = 0.0;
    if (use_couple) {
        cfx = params.couple_fx;
        cfy = params.couple_fy;
        cfz = params.couple_fz;
        ux = ux + 0.5 * cfx * inv_rho;
        uy = uy + 0.5 * cfy * inv_rho;
        uz = uz + 0.5 * cfz * inv_rho;
    }
    var rho_eff = rho;
    if (flag == 5u) {
        ux = params.u_inlet;
        uy = 0.0;
        uz = 0.0;
    } else if (flag == 6u) {
        rho_eff = params.rho_outlet;
    }
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    // Hot bench path (cs_smag == 0, no force, no inlet/outlet cells) keeps
    // the original per-pair feq form; feq_arr is built only under LES.
    var feq_arr: array<f32, 19>;
    var has_feq_arr = false;
    if (params.cs_smag > 0.0) {
        has_feq_arr = true;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let cu_q = f32(CX[q]) * ux + f32(CY[q]) * uy + f32(CZ[q]) * uz;
            feq_arr[q] = W[q] * rho_eff * (1.0 + 3.0 * cu_q + 4.5 * cu_q * cu_q - uu);
        }
    }

    var omega_p_eff = params.omega;
    var omega_m_eff = params.omega_minus;
    if (has_feq_arr) {
        var pi_sq = 0.0;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let fneq = f_loc[q] - feq_arr[q];
            pi_sq = pi_sq + fneq * fneq;
        }
        let tau0 = 1.0 / max(params.omega, 0.1);
        let q_mag = sqrt(max(pi_sq, 0.0));
        let tau_sgs = 0.5 * (sqrt(tau0 * tau0 + 18.0 * params.cs_smag * params.cs_smag * q_mag / max(rho_eff, 1e-4)) - tau0);
        let tau_eff = max(tau0 + tau_sgs, 0.505);
        omega_p_eff = 1.0 / tau_eff;
        if (params.collision_mode == 1u) {
            let tau_minus_eff = 0.1875 / max(tau_eff - 0.5, 1e-4) + 0.5;
            omega_m_eff = 1.0 / tau_minus_eff;
        }
    }
    let ft_coeff = (1.0 - 0.5 * omega_p_eff) * 3.0 * params.body_fx;

    var feq0 = W[0] * rho_eff * (1.0 - uu);
    if (has_feq_arr) {
        feq0 = feq_arr[0];
    }
    store_f(0u, idx, n_cells, f_loc[0] - omega_p_eff * (f_loc[0] - feq0));

    let c_coeff = (1.0 - 0.5 * omega_p_eff) * 3.0;
    var cdot_arr: array<f32, 9>;
    for (var p0: u32 = 0u; p0 < 9u; p0 = p0 + 1u) {
        let qp0 = 1u + 2u * p0;
        cdot_arr[p0] = cfx * f32(CX[qp0]) + cfy * f32(CY[qp0]) + cfz * f32(CZ[qp0]);
    }
    // Collide & Esoteric-Pull store for 9 pairs
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;

        var feq_pos = feq_arr[q_pos];
        var feq_neg = feq_arr[q_neg];
        if (!has_feq_arr) {
            let cu_p = f32(CX[q_pos]) * ux + f32(CY[q_pos]) * uy + f32(CZ[q_pos]) * uz;
            feq_pos = W[q_pos] * rho_eff * (1.0 + 3.0 * cu_p + 4.5 * cu_p * cu_p - uu);
            feq_neg = W[q_neg] * rho_eff * (1.0 - 3.0 * cu_p + 4.5 * cu_p * cu_p - uu);
        }
        var ft_pos = ft_coeff * W[q_pos] * f32(CX[q_pos]) + c_coeff * W[q_pos] * cdot_arr[p];
        var ft_neg = ft_coeff * W[q_neg] * f32(CX[q_neg]) - c_coeff * W[q_neg] * cdot_arr[p];

        var f_star_pos: f32;
        var f_star_neg: f32;
        if (params.collision_mode == 1u) {
            let f_sym = 0.5 * (f_loc[q_pos] + f_loc[q_neg]);
            let f_anti = 0.5 * (f_loc[q_pos] - f_loc[q_neg]);
            let e_sym = 0.5 * (feq_pos + feq_neg);
            let e_anti = 0.5 * (feq_pos - feq_neg);
            let d_sym = omega_p_eff * (f_sym - e_sym);
            let d_anti = omega_m_eff * (f_anti - e_anti);
            f_star_pos = f_loc[q_pos] - d_sym - d_anti + ft_pos;
            f_star_neg = f_loc[q_neg] - d_sym + d_anti + ft_neg;
        } else {
            f_star_pos = f_loc[q_pos] - omega_p_eff * (f_loc[q_pos] - feq_pos) + ft_pos;
            f_star_neg = f_loc[q_neg] - omega_p_eff * (f_loc[q_neg] - feq_neg) + ft_neg;
        }

        let nb = nb_arr[p];
        if (even) {
            store_f(q_neg, nb, n_cells, f_star_pos);
            store_f(q_pos, idx, n_cells, f_star_neg);
        } else {
            store_f(q_pos, nb, n_cells, f_star_pos);
            store_f(q_neg, idx, n_cells, f_star_neg);
        }
    }
}