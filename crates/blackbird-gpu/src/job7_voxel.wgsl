// Job 7 clean-room GPU voxelizer (original WGSL).
// Matches the CPU voxelizer contract in external_lbm.rs:
//   flags 0 = fluid, 1 = solid, 2 = inlet plane (ix=0), 3 = outlet plane (ix=nx-1)
//   wall_q in [0.05, 0.95] from nearest +X ray hit within one dx, else 0.5.
// One invocation per (iy, iz) column: collect every +X ray/triangle hit
// x position, sort ascending (insertion sort; triangle counts here are
// small), then a cell is solid when an odd number of hits lie ahead.

struct VoxParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_tris: u32,
    origin: vec3<f32>,
    dx: f32,
    dy: f32,
    dz: f32,
}

@group(0) @binding(0) var<uniform> params: VoxParams;
@group(0) @binding(1) var<storage, read> tris: array<vec4<f32>>; // per tri: a.xyz, b.xyz, c.xyz (w unused)
@group(0) @binding(2) var<storage, read_write> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> wall_q: array<f32>;

const MAX_HITS: u32 = 64u;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let col = gid.x + gid.y * nwg.x * 64u;
    let n_cols = params.ny * params.nz;
    if (col >= n_cols) {
        return;
    }
    let iy = col % params.ny;
    let iz = col / params.ny;
    let py = params.origin.y + (f32(iy) + 0.000137) * params.dy;
    let pz = params.origin.z + (f32(iz) + 0.000219) * params.dz;

    var hits: array<f32, 64>;
    var n_hits: u32 = 0u;
    for (var t: u32 = 0u; t < params.n_tris; t = t + 1u) {
        let a = tris[t * 3u].xyz;
        let b = tris[t * 3u + 1u].xyz;
        let c = tris[t * 3u + 2u].xyz;
        let ymin = min(a.y, min(b.y, c.y));
        let ymax = max(a.y, max(b.y, c.y));
        let zmin = min(a.z, min(b.z, c.z));
        let zmax = max(a.z, max(b.z, c.z));
        if (py < ymin || py > ymax || pz < zmin || pz > zmax) {
            continue;
        }
        let v0y = b.y - a.y;
        let v0z = b.z - a.z;
        let v1y = c.y - a.y;
        let v1z = c.z - a.z;
        let det = v0y * v1z - v0z * v1y;
        if (abs(det) < 1e-14) {
            continue;
        }
        let dyv = py - a.y;
        let dzv = pz - a.z;
        let u = (dyv * v1z - dzv * v1y) / det;
        let v = (v0y * dzv - v0z * dyv) / det;
        if (u >= -1e-9 && v >= -1e-9 && (u + v) <= 1.0 + 1e-9) {
            if (n_hits < MAX_HITS) {
                hits[n_hits] = a.x + u * (b.x - a.x) + v * (c.x - a.x);
                n_hits = n_hits + 1u;
            }
        }
    }
    // Insertion sort ascending.
    for (var i: u32 = 1u; i < n_hits; i = i + 1u) {
        let key = hits[i];
        var j: i32 = i32(i) - 1;
        loop {
            if (j < 0 || hits[u32(j)] <= key) {
                break;
            }
            hits[u32(j) + 1u] = hits[u32(j)];
            j = j - 1;
        }
        hits[u32(j + 1)] = key;
    }

    let base = (iz * params.ny + iy) * params.nx;
    for (var ix: u32 = 0u; ix < params.nx; ix = ix + 1u) {
        let idx = base + ix;
        wall_q[idx] = 0.5;
        if (ix == 0u) {
            flags[idx] = 2u; // inlet
            continue;
        }
        if (ix == params.nx - 1u) {
            flags[idx] = 3u; // outlet
            continue;
        }
        let px = params.origin.x + f32(ix) * params.dx;
        var ahead: u32 = 0u;
        var min_dist = 1e30;
        for (var h: u32 = 0u; h < n_hits; h = h + 1u) {
            let xh = hits[h];
            if (xh > px) {
                ahead = ahead + 1u;
            }
            let d = abs(xh - px);
            if (d <= params.dx && d < min_dist) {
                min_dist = d;
            }
        }
        if (ahead % 2u == 1u) {
            flags[idx] = 1u; // solid
        } else {
            flags[idx] = 0u; // fluid
        }
        if (ahead % 2u == 0u && min_dist < 1e29) {
            wall_q[idx] = clamp(min_dist / params.dx, 0.05, 0.95);
        }
    }
}
