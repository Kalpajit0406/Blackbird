//! Job 7 (geometry, fast path): clean-room GPU voxelizer and
//! marching-cubes surface extraction. Original Rust/WGSL.
//!
//! The GPU voxelizer (`job7_voxel.wgsl`) does the same ray-parity
//! along +X work as the CPU voxelizer in `external_lbm.rs`, one
//! invocation per (iy, iz) column. The scalar field for surface
//! extraction is the signed distance to the mesh axis for the
//! analytic test bodies, or the voxel occupancy (0/1) in general:
//! marching cubes (`marching_cubes_mesh`, `:1` region) extracts the
//! iso-surface of any scalar grid field at a chosen level.
//!
//! Honesty limits: the GPU voxelizer caps ray hits per column at 64
//! (see `GPU_VOXEL_MAX_HITS`), so meshes whose rays pass through
//! more than 64 triangles in one column will differ from the CPU
//! path. Marching cubes here produces triangle soup (no vertex
//! welding); it is a data product for the UI mesh view, not a
//! renderer by itself.

/// Length below which a gradient has no direction.
///
/// `1e-300` is just above the smallest normal `f64`, so this only absorbs a
/// gradient that is exactly zero (or denormal); a real gradient of `1e-12` is
/// normalised to unit length as usual. See its use site: it is a numerical
/// guard for a flat field, not a physical scale.
const DEGENERATE_GRADIENT_LEN: f64 = 1.0e-300;


use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::external_lbm::VoxelGrid;
use crate::{GpuError, block_on_ready, probe_gpu, request_compute_device};

/// Ray hits kept per column in the GPU voxelizer kernel.
pub const GPU_VOXEL_MAX_HITS: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VoxParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_tris: u32,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    _pad0: u32,
    _pad1: u32,
}

pub struct GpuVoxelResult {
    pub grid: VoxelGrid,
    pub adapter_name: String,
    pub elapsed_ms: f64,
    pub tris: usize,
    pub max_hits_per_column_estimate: usize,
}

/// Voxelize a closed triangle mesh on the GPU (Job 7 fast path).
/// Same flags/wall_q contract as `voxelize_mesh_to_grid`, including the same
/// input validation (`validate_voxel_inputs`).
pub fn voxelize_mesh_gpu(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<GpuVoxelResult, GpuError> {
    crate::external_lbm::validate_voxel_inputs(
        positions, triangles, domain_min, domain_max, nx, ny, nz,
    )?;
    let report = probe_gpu()?;
    let dx = (domain_max[0] - domain_min[0]) / (nx - 1) as f64;
    let dy = (domain_max[1] - domain_min[1]) / (ny - 1) as f64;
    let dz = (domain_max[2] - domain_min[2]) / (nz - 1) as f64;

    // Triangle-soup vertex buffer: a, b, c per triangle (w unused).
    let mut soup: Vec<f32> = Vec::with_capacity(triangles.len() * 12);
    for t in triangles {
        for &vi in t.iter() {
            let p = positions[vi];
            soup.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
        }
    }

    let instance = wgpu::Instance::default();
    let adapter = block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;
    let (device, queue, _) = request_compute_device(&adapter)?;

    let params = VoxParams {
        nx: nx as u32,
        ny: ny as u32,
        nz: nz as u32,
        n_tris: triangles.len() as u32,
        origin_x: domain_min[0] as f32,
        origin_y: domain_min[1] as f32,
        origin_z: domain_min[2] as f32,
        dx: dx as f32,
        dy: dy as f32,
        dz: dz as f32,
        _pad0: 0,
        _pad1: 0,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("job7_vox_params"),
        contents: bytemuck::cast_slice(&[params]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let tris_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("job7_vox_tris"),
        contents: bytemuck::cast_slice(&soup),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let n_cells = nx * ny * nz;
    let flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("job7_vox_flags"),
        size: (n_cells * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let wallq_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("job7_vox_wallq"),
        size: (n_cells * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("job7_voxel"),
        source: wgpu::ShaderSource::Wgsl(include_str!("job7_voxel.wgsl").into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("job7_vox_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("job7_voxel_pipe"),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("job7_vox_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        })),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("job7_vox_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: tris_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: flags_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wallq_buf.as_entire_binding() },
        ],
    });

    let n_cols = (ny * nz) as u32;
    let wg_x = n_cols.div_ceil(64);
    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, 1, 1);
    }
    queue.submit(Some(enc.finish()));
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let read_back = |buf: &wgpu::Buffer| -> Result<Vec<u8>, GpuError> {
        let size = buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("job7_vox_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc2.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        queue.submit(Some(enc2.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| GpuError::DeviceRequest(e.to_string()))?
            .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;
        let data = slice.get_mapped_range();
        let out = data.map_err(|e| GpuError::DeviceRequest(e.to_string()))?.to_vec();
        staging.unmap();
        Ok(out)
    };

    let flags_bytes = read_back(&flags_buf)?;
    let wallq_bytes = read_back(&wallq_buf)?;
    let flags: Vec<u32> = bytemuck::cast_slice(&flags_bytes).to_vec();
    let wall_q: Vec<f32> = bytemuck::cast_slice(&wallq_bytes).to_vec();
    let solid_count = flags.iter().filter(|&&f| f == 1).count();
    // Heuristic hit estimate: distinct hit planes cannot exceed the
    // triangle count; report it plainly instead of a fitted number.
    let hits_est = triangles.len().min(GPU_VOXEL_MAX_HITS as usize);

    Ok(GpuVoxelResult {
        grid: VoxelGrid {
            nx,
            ny,
            nz,
            flags,
            wall_q,
            solid_count,
            dx,
            origin: domain_min,
        },
        adapter_name: report.name.clone(),
        elapsed_ms,
        tris: triangles.len(),
        max_hits_per_column_estimate: hits_est,
    })
}

// ---------------------------------------------------------------------------
// Marching cubes (original clean-room implementation).
//
// Scalar field f on grid nodes (nx, ny, nz), iso level L. For each cell
// with corners straddling L, emit triangles whose vertices lie on the
// cell edges by linear interpolation. Corner/edge tables follow the
// standard public-domain marching-cubes case decomposition (Lorensen
// & Cline 1987, public literature): tri_table below is the compact
// edge-index form; output is unindexed triangle soup.
// ---------------------------------------------------------------------------

// Corner offsets (dx, dy, dz) in {0,1}^3, index bits: x=1, y=2, z=4.
const MC_CORNER: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];
// Edge endpoints (corner pairs) for the 12 cube edges, standard order:
// edges 0-3 bottom face, 4-7 top face, 8-11 verticals.
const MC_EDGE: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];
// Cube faces in cycle order: (corners, edges), edge i joins corner i
// to corner i+1 (mod 4). Used by the face-loop surface construction
// in `marching_cubes_mesh` (Lorensen & Cline 1987, public literature;
// this loop construction is an original clean-room implementation).
const MC_FACES: [([usize; 4], [usize; 4]); 6] = [
    ([0, 1, 2, 3], [0, 1, 2, 3]), // z = 0
    ([4, 5, 6, 7], [4, 5, 6, 7]), // z = 1
    ([0, 1, 5, 4], [0, 9, 4, 8]), // y = 0
    ([3, 2, 6, 7], [2, 10, 6, 11]), // y = 1
    ([0, 3, 7, 4], [3, 11, 7, 8]), // x = 0
    ([1, 2, 6, 5], [1, 10, 5, 9]), // x = 1
];

/// Extract the iso-surface of a scalar field as triangle soup
/// (positions only, unindexed). `field` is row-major over
/// (nx, ny, nz), index = (iz*ny + iy)*nx + ix. Node positions are
/// origin + index*spacing. Cells with no straddling edge emit nothing.
pub fn marching_cubes_mesh(
    field: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    origin: [f64; 3],
    spacing: [f64; 3],
    iso: f64,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut normals: Vec<[f64; 3]> = Vec::new();
    if nx < 2 || ny < 2 || nz < 2 || field.len() < nx * ny * nz {
        return (positions, normals);
    }
    let node_pos = |x: usize, y: usize, z: usize| -> [f64; 3] {
        [
            origin[0] + x as f64 * spacing[0],
            origin[1] + y as f64 * spacing[1],
            origin[2] + z as f64 * spacing[2],
        ]
    };
    let grad = |x: usize, y: usize, z: usize| -> [f64; 3] {
        let gx = (field[idx(x + 1, y, z)] - field[idx(x - 1, y, z)]) / (2.0 * spacing[0]);
        let gy = (field[idx(x, y + 1, z)] - field[idx(x, y - 1, z)]) / (2.0 * spacing[1]);
        let gz = (field[idx(x, y, z + 1)] - field[idx(x, y, z - 1)]) / (2.0 * spacing[2]);
        [gx, gy, gz]
    };
    for iz in 0..nz - 1 {
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let mut corners = [[0.0_f64; 3]; 8];
                let mut vals = [0.0_f64; 8];
                let mut case: usize = 0;
                for (c, off) in MC_CORNER.iter().enumerate() {
                    let (x, y, z) = (ix + off[0], iy + off[1], iz + off[2]);
                    corners[c] = node_pos(x, y, z);
                    vals[c] = field[idx(x, y, z)];
                    if vals[c] > iso {
                        case |= 1 << c;
                    }
                }
                if case == 0 || case == 255 {
                    continue;
                }
                // Edge vertices by linear interpolation.
                let mut ev: [[f64; 3]; 12] = [[0.0; 3]; 12];
                let mut en: [[f64; 3]; 12] = [[0.0; 3]; 12];
                let mut has = [false; 12];
                for (e, &[a, b]) in MC_EDGE.iter().enumerate() {
                    if (vals[a] > iso) != (vals[b] > iso) {
                        let t = (iso - vals[a]) / (vals[b] - vals[a]);
                        let (pa, pb) = (corners[a], corners[b]);
                        ev[e] = [
                            pa[0] + t * (pb[0] - pa[0]),
                            pa[1] + t * (pb[1] - pa[1]),
                            pa[2] + t * (pb[2] - pa[2]),
                        ];
                        has[e] = true;
                        // Normal from gradient interpolated along the edge:
                        // use the two corner gradient estimates.
                        let ca = MC_CORNER[a];
                        let cb = MC_CORNER[b];
                        let (ax, ay, az) = (ix + ca[0], iy + ca[1], iz + ca[2]);
                        let (bx, by, bz) = (ix + cb[0], iy + cb[1], iz + cb[2]);
                        // Interior nodes only for central differences;
                        // clamp targets to a safe interior range.
                        let clamp_i = |v: usize, n: usize| v.clamp(1, n - 2);
                        let ga = grad(
                            clamp_i(ax, nx),
                            clamp_i(ay, ny),
                            clamp_i(az, nz),
                        );
                        let gb = grad(
                            clamp_i(bx, nx),
                            clamp_i(by, ny),
                            clamp_i(bz, nz),
                        );
                        let g = [
                            ga[0] + t * (gb[0] - ga[0]),
                            ga[1] + t * (gb[1] - ga[1]),
                            ga[2] + t * (gb[2] - ga[2]),
                        ];
                        // A field that is flat along this edge has no normal
                        // direction. Dividing the (zero) gradient by this
                        // denormal-level length keeps the result exactly zero
                        // instead of fabricating a direction, and the winding test
                        // further down reads `gdot == 0` as "no opinion" and keeps
                        // the fan winding. Named so the value is not mistaken for
                        // a physical tolerance.
                        let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
                            .sqrt()
                            .max(DEGENERATE_GRADIENT_LEN);
                        en[e] = [g[0] / len, g[1] / len, g[2] / len];
                    }
                }
                // Face-loop construction: connect crossing edges that
                // share a cell face (pairing around the inside region
                // on 4-crossing faces), walk the resulting cycles and
                // fan-triangulate each loop. Winding is set so triangle
                // normals point out of the f > iso region (against the
                // field gradient); output vertex normals are outward.
                let mut adj: [[i32; 2]; 12] = [[-1; 2]; 12];
                let link = |a: usize, b: usize, adj: &mut [[i32; 2]; 12]| {
                    for slot in adj[a].iter_mut() {
                        if *slot < 0 {
                            *slot = b as i32;
                            break;
                        }
                    }
                    for slot in adj[b].iter_mut() {
                        if *slot < 0 {
                            *slot = a as i32;
                            break;
                        }
                    }
                };
                for &(fcorners, fedges) in MC_FACES.iter() {
                    // Crossing edges in face-cycle order with positions.
                    let mut cross_pos: Vec<usize> = Vec::new();
                    let mut cross_edge: Vec<usize> = Vec::new();
                    for (i, &e) in fedges.iter().enumerate() {
                        if has[e] {
                            cross_pos.push(i);
                            cross_edge.push(e);
                        }
                    }
                    if cross_edge.len() == 2 {
                        link(cross_edge[0], cross_edge[1], &mut adj);
                    } else if cross_edge.len() == 4 {
                        // Pair around the inside region: segment from
                        // crossing 0 to crossing 1 (cycle order) holds
                        // corners (pos0+1 ..= pos1). Inside if any set.
                        let seg_has_inside = (cross_pos[0] + 1..=cross_pos[1])
                            .any(|k| case & (1 << fcorners[k % 4]) != 0);
                        if seg_has_inside {
                            link(cross_edge[0], cross_edge[1], &mut adj);
                            link(cross_edge[2], cross_edge[3], &mut adj);
                        } else {
                            link(cross_edge[1], cross_edge[2], &mut adj);
                            link(cross_edge[3], cross_edge[0], &mut adj);
                        }
                    }
                }
                let mut visited = [false; 12];
                for start_e in 0..12usize {
                    if !has[start_e] || visited[start_e] || adj[start_e][0] < 0 {
                        continue;
                    }
                    // Walk the cycle containing start_e.
                    let mut cyc: Vec<usize> = Vec::new();
                    let mut cur = start_e as i32;
                    let mut prev = -1i32;
                    loop {
                        if cur < 0 || visited[cur as usize] {
                            break;
                        }
                        visited[cur as usize] = true;
                        cyc.push(cur as usize);
                        let nbrs = adj[cur as usize];
                        let next = if nbrs[0] != prev {
                            nbrs[0]
                        } else {
                            nbrs[1]
                        };
                        if next < 0 || next as usize == start_e {
                            break;
                        }
                        prev = cur;
                        cur = next;
                    }
                    if cyc.len() < 3 {
                        continue;
                    }
                    let push_v = |e: usize,
                                  positions: &mut Vec<[f64; 3]>,
                                  normals: &mut Vec<[f64; 3]>| {
                        positions.push(ev[e]);
                        normals.push([-en[e][0], -en[e][1], -en[e][2]]);
                    };
                    for i in 1..cyc.len() - 1 {
                        let tri = [cyc[0], cyc[i], cyc[i + 1]];
                        // Orient outward (against field gradient).
                        let (pa, pb, pc) = (ev[tri[0]], ev[tri[1]], ev[tri[2]]);
                        let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                        let w = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                        let n = [
                            u[1] * w[2] - u[2] * w[1],
                            u[2] * w[0] - u[0] * w[2],
                            u[0] * w[1] - u[1] * w[0],
                        ];
                        let gdot = n[0] * (en[tri[0]][0] + en[tri[1]][0] + en[tri[2]][0])
                            + n[1] * (en[tri[0]][1] + en[tri[1]][1] + en[tri[2]][1])
                            + n[2] * (en[tri[0]][2] + en[tri[1]][2] + en[tri[2]][2]);
                        let order = if gdot > 0.0 {
                            [tri[0], tri[2], tri[1]]
                        } else {
                            tri
                        };
                        for &e in order.iter() {
                            push_v(e, &mut positions, &mut normals);
                        }
                    }
                }
            }
        }
    }
    (positions, normals)
}

/// Signed volume of a closed triangle soup (divergence theorem,
/// V = sum over triangles of dot(a, cross(b, c)) / 6).
pub fn mesh_signed_volume(positions: &[[f64; 3]]) -> f64 {
    let mut v = 0.0_f64;
    for tri in positions.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let cx = b[1] * c[2] - b[2] * c[1];
        let cy = b[2] * c[0] - b[0] * c[2];
        let cz = b[0] * c[1] - b[1] * c[0];
        v += (a[0] * cx + a[1] * cy + a[2] * cz) / 6.0;
    }
    v
}

/// Total triangle area of triangle soup.
pub fn mesh_total_area(positions: &[[f64; 3]]) -> f64 {
    let mut a = 0.0_f64;
    for tri in positions.as_chunks::<3>().0 {
        let (p, q, r) = (tri[0], tri[1], tri[2]);
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let w = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        let cx = u[1] * w[2] - u[2] * w[1];
        let cy = u[2] * w[0] - u[0] * w[2];
        let cz = u[0] * w[1] - u[1] * w[0];
        a += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::external_lbm::voxelize_mesh_to_grid;
    use crate::job4_mesh::sphere_mesh;

    #[test]
    fn gpu_voxelizer_matches_cpu_on_sphere() {
        let (pos, tris) = sphere_mesh([0.35, 0.5, 0.5], 0.08, 12, 16).expect("analytic sphere");
        let (nx, ny, nz) = (48usize, 40usize, 40usize);
        let dmin = [0.0, 0.0, 0.0];
        let dmax = [1.2, 1.0, 1.0];
        let cpu = voxelize_mesh_to_grid(&pos, &tris, dmin, dmax, nx, ny, nz)
            .expect("valid voxel inputs");
        let Ok(gpu) = voxelize_mesh_gpu(&pos, &tris, dmin, dmax, nx, ny, nz) else {
            return; // no adapter in this environment: CPU gate still runs elsewhere
        };
        let solid_mismatch = cpu
            .flags
            .iter()
            .zip(gpu.grid.flags.iter())
            .filter(|(&a, &b)| a != b)
            .count();
        assert_eq!(solid_mismatch, 0, "flag mismatch cells: {solid_mismatch}");
        assert_eq!(cpu.solid_count, gpu.grid.solid_count);
        let mut max_q_err = 0.0_f32;
        for (&a, &b) in cpu.wall_q.iter().zip(gpu.grid.wall_q.iter()) {
            max_q_err = max_q_err.max((a - b).abs());
        }
        assert!(max_q_err < 0.02, "wall_q max err {max_q_err}");
    }

    #[test]
    fn marching_cubes_sphere_volume_and_area() {
        // Analytic signed-distance field of a sphere, R = 1.5 at centre.
        let (nx, ny, nz) = (33usize, 33usize, 33usize);
        let origin = [0.0_f64; 3];
        let spacing = [0.1_f64; 3];
        let center = [1.6_f64, 1.6_f64, 1.6_f64];
        let radius = 1.5_f64;
        let mut field = vec![0.0_f64; nx * ny * nz];
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let p = [
                        origin[0] + ix as f64 * 0.1,
                        origin[1] + iy as f64 * 0.1,
                        origin[2] + iz as f64 * 0.1,
                    ];
                    let d = ((p[0] - center[0]).powi(2)
                        + (p[1] - center[1]).powi(2)
                        + (p[2] - center[2]).powi(2))
                    .sqrt();
                    field[(iz * ny + iy) * nx + ix] = d - radius;
                }
            }
        }
        let (positions, _normals) = marching_cubes_mesh(
            &field, nx, ny, nz, origin, spacing, 0.0,
        );
        assert!(!positions.is_empty());
        let vol = mesh_signed_volume(&positions).abs();
        let vol_exact = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
        let rel = (vol - vol_exact).abs() / vol_exact;
        assert!(rel < 0.03, "sphere volume rel err {rel} (vol={vol}, exact={vol_exact})");
        let area = mesh_total_area(&positions);
        let area_exact = 4.0 * std::f64::consts::PI * radius * radius;
        let rel_a = (area - area_exact).abs() / area_exact;
        assert!(rel_a < 0.05, "sphere area rel err {rel_a}");
    }

    #[test]
    fn marching_cubes_box_volume() {
        // Box field: f = max-norm distance to a centred box surface.
        let (nx, ny, nz) = (25usize, 25usize, 25usize);
        let mut field = vec![0.0_f64; nx * ny * nz];
        let half = 0.8_f64;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let (x, y, z) = (
                        ix as f64 * 0.1 - 1.2,
                        iy as f64 * 0.1 - 1.2,
                        iz as f64 * 0.1 - 1.2,
                    );
                    let dx = x.abs() - half;
                    let dy = y.abs() - half;
                    let dz = z.abs() - half;
                    // Inside negative, outside positive (approx. SDF).
                    let outside = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
                    let inside = dx.max(dy).max(dz).min(0.0);
                    field[(iz * ny + iy) * nx + ix] = outside + inside;
                }
            }
        }
        let (positions, _) = marching_cubes_mesh(
            &field,
            nx,
            ny,
            nz,
            [-1.2; 3],
            [0.1; 3],
            0.0,
        );
        let vol = mesh_signed_volume(&positions).abs();
        let vol_exact = (2.0 * half).powi(3);
        let rel = (vol - vol_exact).abs() / vol_exact;
        assert!(rel < 0.06, "box volume rel err {rel} (vol={vol}, exact={vol_exact})");
    }
}
