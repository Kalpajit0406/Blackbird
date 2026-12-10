// Clean-room D3Q19 BGK LBM compute shader with FP16 storage + FP32 arithmetic
// Single-buffer in-place Esoteric-Pull streaming (Lehmann 2022, Computation 10(6):92).
// Requires SHADER_F16. Storage split into f_lo (q=0..9) and f_hi (q=10..18)
// so each binding stays well below max_storage_buffer_binding_size at 384^3.
enable f16;

struct LbmParams {
    nx: u32,
    ny: u32,
    nz: u32,
    step_parity: u32,
    omega: f32,
    body_fx: f32,
    u_lid: f32,
    _pad: f32,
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
    if (q < 10u) {
        return f32(f_lo[q * n_cells + idx]);
    } else {
        return f32(f_hi[(q - 10u) * n_cells + idx]);
    }
}

fn store_f(q: u32, idx: u32, n_cells: u32, val: f32) {
    if (q < 10u) {
        f_lo[q * n_cells + idx] = f16(val);
    } else {
        f_hi[(q - 10u) * n_cells + idx] = f16(val);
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
    let y = (idx / params.nx) % params.ny;
    var fl: u32 = 0u;
    if (y == 0u) {
        fl = 1u;
    } else if (y == params.ny - 1u) {
        fl = 2u;
    }
    flags[idx] = fl;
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
    if (flag != 0u) {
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
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    // Collide q = 0
    let feq0 = W[0] * rho * (1.0 - uu);
    store_f(0u, idx, n_cells, f_loc[0] - params.omega * (f_loc[0] - feq0));

    // Collide & Esoteric-Pull store for 9 pairs
    for (var p: u32 = 0u; p < 9u; p = p + 1u) {
        let q_pos = 1u + 2u * p;
        let q_neg = q_pos + 1u;

        let cu_pos = f32(CX[q_pos]) * ux + f32(CY[q_pos]) * uy + f32(CZ[q_pos]) * uz;
        let feq_pos = W[q_pos] * rho * (1.0 + 3.0 * cu_pos + 4.5 * cu_pos * cu_pos - uu);
        let f_star_pos = f_loc[q_pos] - params.omega * (f_loc[q_pos] - feq_pos);

        let cu_neg = -cu_pos;
        let feq_neg = W[q_neg] * rho * (1.0 + 3.0 * cu_neg + 4.5 * cu_neg * cu_neg - uu);
        let f_star_neg = f_loc[q_neg] - params.omega * (f_loc[q_neg] - feq_neg);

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
