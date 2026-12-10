// Clean-room D3Q19 BGK LBM compute shader with FP16 storage + FP32 arithmetic
// (Lehmann 2022 Esoteric-Pull / SoA pattern). Requires SHADER_F16.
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
@group(0) @binding(1) var<storage, read> f_in: array<f16>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f16>;
@group(0) @binding(3) var<storage, read> flags: array<u32>; // 0=fluid, 1=wall, 2=moving_lid

const CX: array<i32, 19> = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const CY: array<i32, 19> = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1);
const CZ: array<i32, 19> = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1);
const OPP: array<u32, 19> = array<u32, 19>(0u, 2u, 1u, 4u, 3u, 6u, 5u, 8u, 7u, 10u, 9u, 12u, 11u, 14u, 13u, 16u, 15u, 18u, 17u);
const W: array<f32, 19> = array<f32, 19>(
    0.33333334,
    0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556,
    0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778
);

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
    let x = i32(idx % params.nx);
    let y = i32((idx / params.nx) % params.ny);
    let z = i32(idx / (params.nx * params.ny));

    if (flag != 0u) {
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            f_out[q * n_cells + idx] = f16(W[q]);
        }
        return;
    }

    var f_loc: array<f32, 19>;
    var rho: f32 = 0.0;
    var ux: f32 = 0.0;
    var uy: f32 = 0.0;
    var uz: f32 = 0.0;

    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let nx_i = (x - CX[q] + i32(params.nx)) % i32(params.nx);
        let ny_i = clamp(y - CY[q], 0, i32(params.ny) - 1);
        let nz_i = (z - CZ[q] + i32(params.nz)) % i32(params.nz);
        let nb = u32(nz_i) * params.nx * params.ny + u32(ny_i) * params.nx + u32(nx_i);
        var fq: f32;
        if (flags[nb] == 1u) {
            fq = f32(f_in[OPP[q] * n_cells + idx]);
        } else if (flags[nb] == 2u) {
            fq = f32(f_in[OPP[q] * n_cells + idx]) + 6.0 * W[q] * f32(CX[q]) * params.u_lid;
        } else {
            fq = f32(f_in[q * n_cells + nb]);
        }
        f_loc[q] = fq;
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

    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let cu = f32(CX[q]) * ux + f32(CY[q]) * uy + f32(CZ[q]) * uz;
        let feq = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
        let force_term = (1.0 - 0.5 * params.omega) * 3.0 * W[q] * f32(CX[q]) * params.body_fx;
        f_out[q * n_cells + idx] = f16(f_loc[q] - params.omega * (f_loc[q] - feq) + force_term);
    }
}
