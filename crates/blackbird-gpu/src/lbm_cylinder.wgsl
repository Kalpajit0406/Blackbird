// Clean-room D3Q19 BGK LBM compute shader for live cylinder vortex shedding
// (inlet velocity x=0, zero-gradient outlet x=nx-1, free-slip top/bottom y=0/ny-1,
// bounce-back solid cylinder flag=1, momentum-exchange force output).

struct CylParams {
    nx: u32,
    ny: u32,
    nz: u32,
    _pad0: u32,
    omega: f32,
    u_inlet: f32,
    cyl_cx: f32,
    cyl_cy: f32,
    cyl_r: f32,
    _pad1: f32,
    _pad2: f32,
    // Density floor, supplied by the host from MIN_LATTICE_RHO so the shader
    // and the CPU fallback refuse at the same value.
    rho_floor: f32,
};

@group(0) @binding(0) var<uniform> params: CylParams;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>; // 0=fluid, 1=solid_cyl, 2=inlet, 3=outlet
@group(0) @binding(4) var<storage, read_write> macro_out: array<vec4<f32>>; // (ux, uy, fx_cyl, fy_cyl)
@group(0) @binding(5) var<storage, read_write> rho_out: array<f32>; // per-cell density, for the mass-conservation diagnostic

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

fn feq_q(q: u32, rho: f32, ux: f32, uy: f32, uz: f32, uu: f32) -> f32 {
    let cu = f32(CX[q]) * ux + f32(CY[q]) * uy + f32(CZ[q]) * uz;
    return W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
}

fn ray_circle_q(px: f32, py: f32, dx: f32, dy: f32, cx: f32, cy: f32, r: f32) -> f32 {
    let ox = px - cx;
    let oy = py - cy;
    let a = dx * dx + dy * dy;
    if (a < 1e-6) {
        return 0.5;
    }
    let b = 2.0 * (ox * dx + oy * dy);
    let c = ox * ox + oy * oy - r * r;
    let disc = max(b * b - 4.0 * a * c, 0.0);
    let t = (-b - sqrt(disc)) / (2.0 * a);
    return clamp(t, 0.05, 0.99);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_cells = params.nx * params.ny * params.nz;
    let idx = gid.x;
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
        macro_out[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        rho_out[idx] = 0.0;
        return;
    }

    if (flag == 2u) {
        // Inlet: equilibrium at u = (u_inlet, 0, 0), rho = 1.0
        let uu = 1.5 * params.u_inlet * params.u_inlet;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            f_out[q * n_cells + idx] = feq_q(q, 1.0, params.u_inlet, 0.0, 0.0, uu);
        }
        macro_out[idx] = vec4<f32>(params.u_inlet, 0.0, 0.0, 0.0);
        rho_out[idx] = 1.0;
        return;
    }

    if (flag == 3u) {
        // Outlet: zero-gradient copy from x - 1
        let prev_x = max(x - 1, 0);
        let nb = u32(z) * params.nx * params.ny + u32(y) * params.nx + u32(prev_x);
        var rho_o: f32 = 0.0;
        for (var q: u32 = 0u; q < 19u; q = q + 1u) {
            let fv = f_in[q * n_cells + nb];
            f_out[q * n_cells + idx] = fv;
            rho_o = rho_o + fv;
        }
        macro_out[idx] = vec4<f32>(params.u_inlet, 0.0, 0.0, 0.0);
        rho_out[idx] = rho_o;
        return;
    }

    var f_loc: array<f32, 19>;
    var rho: f32 = 0.0;
    var ux: f32 = 0.0;
    var uy: f32 = 0.0;
    var uz: f32 = 0.0;
    var fx_cyl: f32 = 0.0;
    var fy_cyl: f32 = 0.0;

    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let nx_i = clamp(x - CX[q], 0, i32(params.nx) - 1);
        let ny_raw = y - CY[q];
        // Free-slip top/bottom walls: mirror y when out of bounds
        let ny_i = clamp(ny_raw, 0, i32(params.ny) - 1);
        var q_pull = q;
        if (ny_raw < 0 || ny_raw >= i32(params.ny)) {
            // Reflect CY component for free-slip specular reflection
            for (var qq: u32 = 0u; qq < 19u; qq = qq + 1u) {
                if (CX[qq] == CX[q] && CY[qq] == -CY[q] && CZ[qq] == CZ[q]) {
                    q_pull = qq;
                    break;
                }
            }
        }
        var nz_i = z - CZ[q];
        if (nz_i < 0) { nz_i = nz_i + i32(params.nz); }
        if (nz_i >= i32(params.nz)) { nz_i = nz_i - i32(params.nz); }

        let nb = u32(nz_i) * params.nx * params.ny + u32(ny_i) * params.nx + u32(nx_i);
        var fq: f32;
        if (flags[nb] == 1u) {
            // Half-way bounce-back on cylinder wall + momentum-exchange force
            let f_hit = f_in[OPP[q] * n_cells + idx];
            fq = f_hit;
            fx_cyl = fx_cyl + 2.0 * f_hit * f32(CX[OPP[q]]);
            fy_cyl = fy_cyl + 2.0 * f_hit * f32(CY[OPP[q]]);
        } else {
            fq = f_in[q_pull * n_cells + nb];
        }
        f_loc[q] = fq;
        rho = rho + fq;
        ux = ux + fq * f32(CX[q]);
        uy = uy + fq * f32(CY[q]);
        uz = uz + fq * f32(CZ[q]);
    }

    // A collapsed cell is left at rest. `1.0 / max(rho, 1e-4)` made a 1e-20
    // cell report a 1e16 velocity, so a single bad cell produced a huge drag
    // coefficient instead of a reported divergence. The host reads `rho_out`
    // and refuses the step.
    if (rho > params.rho_floor && rho < 1.0e30) {
        let inv_rho = 1.0 / rho;
        ux = ux * inv_rho;
        uy = uy * inv_rho;
        uz = uz * inv_rho;
    } else {
        ux = 0.0;
        uy = 0.0;
        uz = 0.0;
    }
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let feq = feq_q(q, rho, ux, uy, uz, uu);
        f_out[q * n_cells + idx] = f_loc[q] - params.omega * (f_loc[q] - feq);
    }
    macro_out[idx] = vec4<f32>(ux, uy, fx_cyl, fy_cyl);
    rho_out[idx] = rho;
}
