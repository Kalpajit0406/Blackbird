// Clean-room D3Q19 External-Flow LBM compute shader with Smagorinsky LES
// and Bouzidi interpolated bounce-back.
//
// `forces` accumulates `-(f_incident + f_reflected) * c_q` over wall links so
// the host can report a time-averaged momentum-exchange force over a window
// instead of a single phase-dependent snapshot. The host zeroes the buffer at
// the start of the averaging window and divides by the window length.

struct ExtLbmParams {
    nx: u32,
    ny: u32,
    nz: u32,
    step_idx: u32,
    omega_0: f32,
    cs_smag: f32,
    u_inlet: f32,
    // Density floor, from MIN_LATTICE_RHO on the host.
    rho_floor: f32,
};

@group(0) @binding(0) var<uniform> params: ExtLbmParams;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>; // 0=fluid, 1=solid, 2=inlet, 3=outlet, 4=slip_wall
@group(0) @binding(4) var<storage, read_write> forces: array<vec4<f32>>; // (fx, fy, fz, speed) per cell
@group(0) @binding(5) var<storage, read> wall_q: array<f32>; // normalized Bouzidi sub-voxel wall distance (0.05..0.95)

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

    if (flag == 1u) {
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            f_out[q * n_cells + idx] = W[q];
        }
        forces[idx] = forces[idx] + vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    if (flag == 2u) {
        let uu = 1.5 * params.u_inlet * params.u_inlet;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let cu = f32(CX[q]) * params.u_inlet;
            f_out[q * n_cells + idx] = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
        }
        forces[idx] = forces[idx] + vec4<f32>(0.0, 0.0, 0.0, params.u_inlet);
        return;
    }

    if (flag == 3u) {
        // Non-reflecting pressure outlet (rho = 1.0, extrapolated velocity from x - 1)
        let prev_x = max(x - 1, 0);
        let nb = u32(z) * params.nx * params.ny + u32(y) * params.nx + u32(prev_x);
        var rho_nb: f32 = 0.0;
        var ux_nb: f32 = 0.0;
        var uy_nb: f32 = 0.0;
        var uz_nb: f32 = 0.0;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let fv = f_in[q * n_cells + nb];
            rho_nb = rho_nb + fv;
            ux_nb = ux_nb + fv * f32(CX[q]);
            uy_nb = uy_nb + fv * f32(CY[q]);
            uz_nb = uz_nb + fv * f32(CZ[q]);
        }
        let inv_r = 1.0 / max(rho_nb, 1e-4);
        let vx = ux_nb * inv_r;
        let vy = uy_nb * inv_r;
        let vz = uz_nb * inv_r;
        let uu_o = 1.5 * (vx * vx + vy * vy + vz * vz);
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let cu = f32(CX[q]) * vx + f32(CY[q]) * vy + f32(CZ[q]) * vz;
            f_out[q * n_cells + idx] = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_o);
        }
        forces[idx] = forces[idx] + vec4<f32>(0.0, 0.0, 0.0, sqrt(vx * vx + vy * vy + vz * vz));
        return;
    }
    var f_loc: array<f32, 19>;
    var rho: f32 = 0.0;
    var ux: f32 = 0.0;
    var uy: f32 = 0.0;
    var uz: f32 = 0.0;
    var fx_acc: f32 = 0.0;
    var fy_acc: f32 = 0.0;
    var fz_acc: f32 = 0.0;

    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let sx = x - CX[q];
        let sy = y - CY[q];
        let sz = z - CZ[q];
        var fq: f32;
        if (sx < 0) {
            let cu = f32(CX[q]) * params.u_inlet;
            fq = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * params.u_inlet * params.u_inlet);
        } else if (sx >= i32(params.nx)) {
            let nb_prev = u32(z) * params.nx * params.ny + u32(y) * params.nx + u32(params.nx - 2u);
            fq = f_in[q * n_cells + nb_prev];
        } else {
            let ny_i = clamp(sy, 0, i32(params.ny) - 1);
            var q_pull = q;
            if (sy < 0 || sy >= i32(params.ny)) {
                for (var qq: u32 = 0u; qq < 19u; qq = qq + 1u) {
                    if (CX[qq] == CX[q] && CY[qq] == -CY[q] && CZ[qq] == CZ[q]) {
                        q_pull = qq;
                        break;
                    }
                }
            }
            let nz_i = (sz + i32(params.nz)) % i32(params.nz);
            let nb = u32(nz_i) * params.nx * params.ny + u32(ny_i) * params.nx + u32(sx);
            if (flags[nb] == 1u) {
                let f_bb = f_in[OPP[q] * n_cells + idx];
                let qw = clamp(wall_q[idx], 0.05, 0.95);
                if (qw < 0.5) {
                    let bx = clamp(x + CX[q], 0, i32(params.nx) - 1);
                    let by = clamp(y + CY[q], 0, i32(params.ny) - 1);
                    let bz = (z + CZ[q] + i32(params.nz)) % i32(params.nz);
                    let b_idx = u32(bz) * params.nx * params.ny + u32(by) * params.nx + u32(bx);
                    let f_back = select(f_bb, f_in[OPP[q] * n_cells + b_idx], flags[b_idx] == 0u);
                    fq = 2.0 * qw * f_bb + (1.0 - 2.0 * qw) * f_back;
                } else {
                    let f_same = f_in[q * n_cells + idx];
                    fq = (0.5 / qw) * f_bb + ((2.0 * qw - 1.0) / (2.0 * qw)) * f_same;
                }
                fx_acc = fx_acc - (f_bb + fq) * f32(CX[q]);
                fy_acc = fy_acc - (f_bb + fq) * f32(CY[q]);
                fz_acc = fz_acc - (f_bb + fq) * f32(CZ[q]);
            } else {
                fq = f_in[q_pull * n_cells + nb];
            }
        }
        f_loc[q] = fq;
        rho = rho + fq;
        ux = ux + fq * f32(CX[q]);
        uy = uy + fq * f32(CY[q]);
        uz = uz + fq * f32(CZ[q]);
    }

    let inv_rho = 1.0 / max(rho, 1e-4);
    ux = ux * inv_rho;
    uy = uy * inv_rho;
    uz = uz * inv_rho;
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    // Smagorinsky LES: compute non-equilibrium momentum flux tensor magnitude
    var pi_neq_sq: f32 = 0.0;
    var feq_arr: array<f32, 19>;
    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let cu = f32(CX[q]) * ux + f32(CY[q]) * uy + f32(CZ[q]) * uz;
        let feq = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
        feq_arr[q] = feq;
        let f_neq = f_loc[q] - feq;
        pi_neq_sq = pi_neq_sq + f_neq * f_neq;
    }
    let tau_0 = 1.0 / max(params.omega_0, 0.1);
    let q_mag = sqrt(max(pi_neq_sq, 0.0));
    let c_s = params.cs_smag;
    let tau_sgs = 0.5 * (sqrt(tau_0 * tau_0 + 18.0 * c_s * c_s * q_mag / max(rho, 1e-4)) - tau_0);
    let omega_eff = 1.0 / max(tau_0 + tau_sgs, 0.505);

    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        f_out[q * n_cells + idx] = f_loc[q] - omega_eff * (f_loc[q] - feq_arr[q]);
    }
    forces[idx] = forces[idx] + vec4<f32>(fx_acc, fy_acc, fz_acc, sqrt(ux * ux + uy * uy + uz * uz));
}
