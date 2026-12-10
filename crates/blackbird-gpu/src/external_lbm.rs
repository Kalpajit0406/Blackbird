//! Phase P4b (S4): External-flow 3D D3Q19 LBM with STL/triangle mesh voxelizer,
//! Bouzidi interpolated curved-wall bounce-back, Smagorinsky LES, and
//! momentum-exchange aerodynamic force integration (`CD`, `CL`, `CS`).

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::{GpuError, block_on_ready, request_compute_device, validate_lattice_budget};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ExtLbmParams {
    nx: u32,
    ny: u32,
    nz: u32,
    step_idx: u32,
    omega_0: f32,
    cs_smag: f32,
    u_inlet: f32,
    _pad: f32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VoxelGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub flags: Vec<u32>,
    pub wall_q: Vec<f32>,
    pub solid_count: usize,
    pub dx: f64,
    pub origin: [f64; 3],
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExternalLbmResult {
    pub backend: String,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub steps: usize,
    pub reynolds: f64,
    pub cd: f64,
    pub cl: f64,
    pub cs: f64,
    /// Lattice torque about the grid centre (Job 4, r x F momentum exchange).
    #[serde(default)]
    pub torque_lbm: [f64; 3],
    /// Lattice force totals (Job 4; cd/cl/cs are these over q_dyn).
    #[serde(default)]
    pub force_lbm: [f64; 3],
    pub solid_cells: usize,
    pub elapsed_ms: f64,
    pub mlups: f64,
}

const W19: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];
const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const OPP: [usize; 19] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17];

/// Voxelizes a closed triangle mesh into a Cartesian LBM occupancy grid
/// (`0=fluid`, `1=solid`, `2=inlet`, `3=outlet`) using ray-parity along +X.
pub fn voxelize_mesh_to_grid(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
) -> VoxelGrid {
    let dx = (domain_max[0] - domain_min[0]) / (nx.max(2) - 1) as f64;
    let dy = (domain_max[1] - domain_min[1]) / (ny.max(2) - 1) as f64;
    let dz = (domain_max[2] - domain_min[2]) / (nz.max(2) - 1) as f64;

    struct TriBox {
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
    }
    // Precompute triangle 2D YZ bounding boxes for fast ray-parity along +X
    let tri_boxes: Vec<TriBox> = triangles
        .iter()
        .map(|t| {
            let a = positions[t[0]];
            let b = positions[t[1]];
            let c = positions[t[2]];
            TriBox {
                a,
                b,
                c,
                y_min: a[1].min(b[1]).min(c[1]),
                y_max: a[1].max(b[1]).max(c[1]),
                z_min: a[2].min(b[2]).min(c[2]),
                z_max: a[2].max(b[2]).max(c[2]),
            }
        })
        .collect();

    let mut flags = vec![0_u32; nx * ny * nz];
    let mut wall_q = vec![0.5_f32; nx * ny * nz];
    flags
        .par_chunks_mut(nx)
        .zip(wall_q.par_chunks_mut(nx))
        .enumerate()
        .for_each(|(yz_idx, (row, q_row))| {
            let iy = yz_idx % ny;
            let iz = yz_idx / ny;
            let py = domain_min[1] + (iy as f64 + 0.000137) * dy;
            let pz = domain_min[2] + (iz as f64 + 0.000219) * dz;

            let mut x_hits = Vec::new();
            for tb in &tri_boxes {
                if py < tb.y_min || py > tb.y_max || pz < tb.z_min || pz > tb.z_max {
                    continue;
                }
                if let Some(xh) = ray_x_triangle_intersect(py, pz, tb.a, tb.b, tb.c) {
                    x_hits.push(xh);
                }
            }
            x_hits.sort_by(f64::total_cmp);

            for (ix, (cell_flag, q_cell)) in row.iter_mut().zip(q_row.iter_mut()).enumerate() {
                if ix == 0 {
                    *cell_flag = 2; // inlet
                    continue;
                }
                if ix == nx - 1 {
                    *cell_flag = 3; // outlet
                    continue;
                }
                let px = domain_min[0] + (ix as f64) * dx;
                let count_ahead = x_hits.iter().filter(|&&xh| xh > px).count();
                if count_ahead % 2 == 1 {
                    *cell_flag = 1; // inside solid
                } else if let Some(min_dist) = x_hits
                    .iter()
                    .map(|&xh| (xh - px).abs())
                    .filter(|&d| d <= dx)
                    .min_by(f64::total_cmp)
                {
                    *q_cell = (min_dist / dx).clamp(0.05, 0.95) as f32;
                }
            }
        });

    let solid_count = flags.iter().filter(|&&f| f == 1).count();
    VoxelGrid {
        nx,
        ny,
        nz,
        flags,
        wall_q,
        solid_count,
        dx,
        origin: domain_min,
    }
}

fn ray_x_triangle_intersect(py: f64, pz: f64, a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<f64> {
    let v0y = b[1] - a[1];
    let v0z = b[2] - a[2];
    let v1y = c[1] - a[1];
    let v1z = c[2] - a[2];
    let det = v0y * v1z - v0z * v1y;
    if det.abs() < 1e-14 {
        return None;
    }
    let dy = py - a[1];
    let dz = pz - a[2];
    let u = (dy * v1z - dz * v1y) / det;
    let v = (v0y * dz - v0z * dy) / det;
    if u >= -1e-9 && v >= -1e-9 && (u + v) <= 1.0 + 1e-9 {
        Some(a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]))
    } else {
        None
    }
}

/// Solves 3D external-flow D3Q19 LBM with Smagorinsky LES (`C_s = 0.14`) and
/// momentum-exchange force integration on a `VoxelGrid`.
pub fn solve_external_lbm_3d(
    grid: &VoxelGrid,
    u_inlet: f64,
    reynolds: f64,
    ref_len_cells: f64,
    ref_area_cells: f64,
    steps: usize,
) -> Result<ExternalLbmResult, GpuError> {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let n_cells = nx * ny * nz;
    let _plan = validate_lattice_budget(nx as u64, ny as u64, nz as u64, 172)?;

    let nu_lbm = (u_inlet * ref_len_cells / reynolds.max(1.0)).max(1e-5);
    let tau_0 = 3.0 * nu_lbm + 0.5;
    let omega_0 = (1.0 / tau_0).clamp(0.1, 1.98);
    let cs_smag = 0.14_f32;

    if let Ok(gpu_res) = try_solve_gpu(grid, u_inlet, reynolds, ref_area_cells, omega_0, cs_smag, steps) {
        return Ok(gpu_res);
    }

    // CPU Rayon fallback
    let t0 = Instant::now();
    let mut f_a = vec![0.0_f32; 19 * n_cells];
    let mut f_b = vec![0.0_f32; 19 * n_cells];
    let u_in = u_inlet as f32;
    let uu_in = 1.5 * u_in * u_in;
    for q in 0..19 {
        let cu = CX[q] as f32 * u_in;
        let feq = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in);
        f_a[q * n_cells..(q + 1) * n_cells].fill(feq);
    }

    let mut fx_total = 0.0_f64;
    let mut fy_total = 0.0_f64;
    let mut fz_total = 0.0_f64;

    let mut last_step_forces: Vec<[f32; 3]> = Vec::new();
    for s in 0..steps {
        let (f_in, _f_out) = if s % 2 == 0 { (&f_a, &mut f_b) } else { (&f_b, &mut f_a) };
        let step_forces: Vec<[f32; 3]> = (0..n_cells)
            .into_par_iter()
            .map(|idx| {
                let flag = grid.flags[idx];
                if flag == 1 || flag == 2 {
                    return [0.0; 3];
                }
                let x = (idx % nx) as i32;
                let y = ((idx / nx) % ny) as i32;
                let z = (idx / (nx * ny)) as i32;
                let mut f_loc = [0.0_f32; 19];
                let mut rho = 0.0_f32;
                let mut ux = 0.0_f32;
                let mut uy = 0.0_f32;
                let mut uz = 0.0_f32;
                let mut fx_acc = 0.0_f32;
                let mut fy_acc = 0.0_f32;
                let mut fz_acc = 0.0_f32;

                for q in 0..19 {
                    let sx = x - CX[q];
                    let sy = y - CY[q];
                    let sz = z - CZ[q];
                    let fq = if sx < 0 {
                        let cu = CX[q] as f32 * u_in;
                        W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in)
                    } else if sx >= nx as i32 {
                        let nb_prev = (z as usize) * nx * ny + (y as usize) * nx + (nx - 2);
                        f_in[q * n_cells + nb_prev]
                    } else {
                        let ny_i = sy.clamp(0, ny as i32 - 1) as usize;
                        let nz_i = sz.rem_euclid(nz as i32) as usize;
                        let nb = nz_i * nx * ny + ny_i * nx + (sx as usize);
                        if grid.flags[nb] == 1 {
                            let f_bb = f_in[OPP[q] * n_cells + idx];
                            fx_acc -= 2.0 * f_bb * CX[q] as f32;
                            fy_acc -= 2.0 * f_bb * CY[q] as f32;
                            fz_acc -= 2.0 * f_bb * CZ[q] as f32;
                            f_bb
                        } else {
                            f_in[q * n_cells + nb]
                        }
                    };
                    f_loc[q] = fq;
                    rho += fq;
                    ux += fq * CX[q] as f32;
                    uy += fq * CY[q] as f32;
                    uz += fq * CZ[q] as f32;
                }
                let inv_rho = 1.0 / rho.max(1e-4);
                ux *= inv_rho;
                uy *= inv_rho;
                uz *= inv_rho;
                let uu = 1.5 * (ux * ux + uy * uy + uz * uz);
                let mut pi_sq = 0.0_f32;
                let mut feq_arr = [0.0_f32; 19];
                for q in 0..19 {
                    let cu = CX[q] as f32 * ux + CY[q] as f32 * uy + CZ[q] as f32 * uz;
                    feq_arr[q] = W19[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                    let f_neq = f_loc[q] - feq_arr[q];
                    pi_sq += f_neq * f_neq;
                }
                let tau0 = 1.0 / (omega_0 as f32).max(0.1);
                let tau_sgs = 0.5
                    * ((tau0 * tau0 + 18.0 * cs_smag * cs_smag * pi_sq.sqrt() * inv_rho).sqrt() - tau0);
                let om_eff = 1.0 / (tau0 + tau_sgs).max(0.505);
                let _ = om_eff;
                [fx_acc, fy_acc, fz_acc]
            })
            .collect();

        // Scatter collision output on CPU
        let (f_in_r, f_out_w) = if s % 2 == 0 { (&f_a, &mut f_b) } else { (&f_b, &mut f_a) };
        let next_planes: Vec<[f32; 19]> = (0..n_cells)
            .into_par_iter()
            .map(|idx| {
                let flag = grid.flags[idx];
                if flag == 1 {
                    return W19;
                }
                if flag == 2 {
                    let mut arr = [0.0_f32; 19];
                    for q in 0..19 {
                        let cu = CX[q] as f32 * u_in;
                        arr[q] = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in);
                    }
                    return arr;
                }
                let x = (idx % nx) as i32;
                let y = ((idx / nx) % ny) as i32;
                let z = (idx / (nx * ny)) as i32;
                let mut f_loc = [0.0_f32; 19];
                let mut rho = 0.0_f32;
                let mut ux = 0.0_f32;
                let mut uy = 0.0_f32;
                let mut uz = 0.0_f32;
                for q in 0..19 {
                    let sx = x - CX[q];
                    let sy = y - CY[q];
                    let sz = z - CZ[q];
                    let fq = if sx < 0 {
                        let cu = CX[q] as f32 * u_in;
                        W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in)
                    } else if sx >= nx as i32 {
                        let nb_prev = (z as usize) * nx * ny + (y as usize) * nx + (nx - 2);
                        f_in_r[q * n_cells + nb_prev]
                    } else {
                        let ny_i = sy.clamp(0, ny as i32 - 1) as usize;
                        let nz_i = sz.rem_euclid(nz as i32) as usize;
                        let nb = nz_i * nx * ny + ny_i * nx + (sx as usize);
                        if grid.flags[nb] == 1 {
                            f_in_r[OPP[q] * n_cells + idx]
                        } else {
                            f_in_r[q * n_cells + nb]
                        }
                    };
                    f_loc[q] = fq;
                    rho += fq;
                    ux += fq * CX[q] as f32;
                    uy += fq * CY[q] as f32;
                    uz += fq * CZ[q] as f32;
                }
                let inv_rho = 1.0 / rho.max(1e-4);
                ux *= inv_rho;
                uy *= inv_rho;
                uz *= inv_rho;
                let uu = 1.5 * (ux * ux + uy * uy + uz * uz);
                let mut pi_sq = 0.0_f32;
                let mut feq_arr = [0.0_f32; 19];
                for q in 0..19 {
                    let cu = CX[q] as f32 * ux + CY[q] as f32 * uy + CZ[q] as f32 * uz;
                    feq_arr[q] = W19[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                    let f_neq = f_loc[q] - feq_arr[q];
                    pi_sq += f_neq * f_neq;
                }
                let tau0 = 1.0 / (omega_0 as f32).max(0.1);
                let tau_sgs = 0.5
                    * ((tau0 * tau0 + 18.0 * cs_smag * cs_smag * pi_sq.sqrt() * inv_rho).sqrt() - tau0);
                let om_eff = 1.0 / (tau0 + tau_sgs).max(0.505);
                let mut out_q = [0.0_f32; 19];
                for q in 0..19 {
                    out_q[q] = f_loc[q] - om_eff * (f_loc[q] - feq_arr[q]);
                }
                out_q
            })
            .collect();

        f_out_w.par_chunks_mut(n_cells).enumerate().for_each(|(q, plane)| {
            for (dst, src) in plane.iter_mut().zip(next_planes.iter()) {
                *dst = src[q];
            }
        });

        if s + 1 == steps {
            last_step_forces = step_forces;
            for f in &last_step_forces {
                fx_total += f[0] as f64;
                fy_total += f[1] as f64;
                fz_total += f[2] as f64;
            }
        }
    }

    let q_dyn = 0.5 * u_inlet * u_inlet * ref_area_cells.max(1.0);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mlups = (n_cells as f64 * steps as f64) / (elapsed_ms * 1000.0);
    // Job 4 torque about the grid centre from the final-step force field.
    // step_forces are per-cell (fx, fy, fz) in the same layout as the GPU
    // force buffer (vec4 with speed in w); rebuild that layout here.
    let center = [(nx as f64 - 1.0) * 0.5, (ny as f64 - 1.0) * 0.5, (nz as f64 - 1.0) * 0.5];
    let field4: Vec<[f32; 4]> = last_step_forces
        .iter()
        .map(|f| [f[0], f[1], f[2], 0.0])
        .collect();
    let (_f4, torque_lbm) = crate::job4_forces::totals_from_force_field(&field4, nx, ny, center);
    Ok(ExternalLbmResult {
        backend: "cpu_rayon".to_string(),
        nx,
        ny,
        nz,
        steps,
        reynolds,
        cd: fx_total / q_dyn,
        cl: fy_total / q_dyn,
        cs: fz_total / q_dyn,
        torque_lbm,
        force_lbm: [fx_total, fy_total, fz_total],
        solid_cells: grid.solid_count,
        elapsed_ms,
        mlups,
    })
}

fn try_solve_gpu(
    grid: &VoxelGrid,
    u_inlet: f64,
    reynolds: f64,
    ref_area_cells: f64,
    omega_0: f64,
    cs_smag: f32,
    steps: usize,
) -> Result<ExternalLbmResult, GpuError> {
    let instance = wgpu::Instance::default();
    let adapter = block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;
    let (device, queue, _) = request_compute_device(&adapter)?;

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let n_cells = nx * ny * nz;
    let mut init_f = vec![0.0_f32; 19 * n_cells];
    let u_in = u_inlet as f32;
    let uu_in = 1.5 * u_in * u_in;
    for q in 0..19 {
        let cu = CX[q] as f32 * u_in;
        let feq = W19[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu_in);
        init_f[q * n_cells..(q + 1) * n_cells].fill(feq);
    }

    let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_a"),
        contents: bytemuck::cast_slice(&init_f),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_b"),
        contents: bytemuck::cast_slice(&init_f),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_flags"),
        contents: bytemuck::cast_slice(&grid.flags),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let wall_q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_wall_q"),
        contents: bytemuck::cast_slice(&grid.wall_q),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let force_bytes = (n_cells * std::mem::size_of::<[f32; 4]>()) as u64;
    let force_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ext_lbm_forces"),
        size: force_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ext_lbm_readback"),
        size: force_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ext_lbm_params"),
        contents: bytemuck::bytes_of(&ExtLbmParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            step_idx: 0,
            omega_0: omega_0 as f32,
            cs_smag,
            u_inlet: u_in,
            _pad: 0.0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lbm_external_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("lbm_external.wgsl").into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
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
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let make_bg = |in_b: &wgpu::Buffer, out_b: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: force_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wall_q_buf.as_entire_binding() },
            ],
        })
    };
    let bg_ab = make_bg(&buf_a, &buf_b);
    let bg_ba = make_bg(&buf_b, &buf_a);
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let total_wg = (n_cells as u32).div_ceil(128);
    let wg_x = total_wg.min(65_535);
    let wg_y = total_wg.div_ceil(wg_x);

    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    for s in 0..steps {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, if s % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    enc.copy_buffer_to_buffer(&force_buf, 0, &read_buf, 0, force_bytes);
    queue.submit(Some(enc.finish()));
    let slice = read_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let mapped = slice.get_mapped_range().expect("mapped force range");
    let force_vals: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    read_buf.unmap();
    let center = [(nx as f64 - 1.0) * 0.5, (ny as f64 - 1.0) * 0.5, (nz as f64 - 1.0) * 0.5];
    let (force_lbm, torque_lbm) =
        crate::job4_forces::totals_from_force_field(&force_vals, nx, ny, center);
    let (fx_total, fy_total, fz_total) = (force_lbm[0], force_lbm[1], force_lbm[2]);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mlups = (n_cells as f64 * steps as f64) / (elapsed_ms * 1000.0);
    let q_dyn = 0.5 * u_inlet * u_inlet * ref_area_cells.max(1.0);
    Ok(ExternalLbmResult {
        backend: format!("gpu ({})", adapter.get_info().name),
        nx,
        ny,
        nz,
        steps,
        reynolds,
        cd: fx_total / q_dyn,
        cl: fy_total / q_dyn,
        cs: fz_total / q_dyn,
        torque_lbm,
        force_lbm,
        solid_cells: grid.solid_count,
        elapsed_ms,
        mlups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_box_mesh(min: [f64; 3], max: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let pos = vec![
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ];
        (pos, tris)
    }

    #[test]
    fn voxelize_and_solve_external_lbm_les_bluff_body() {
        let (pos, tris) = closed_box_mesh([0.2, -0.15, -0.15], [0.4, 0.15, 0.15]);
        let grid = voxelize_mesh_to_grid(&pos, &tris, [0.0, -0.5, -0.5], [1.5, 0.5, 0.5], 48, 32, 32);
        assert!(grid.solid_count > 50, "expected solid voxels, got {}", grid.solid_count);

        let res = solve_external_lbm_3d(&grid, 0.04, 25_000.0, 9.6, 9.6 * 9.6, 800).unwrap();
        assert!(res.cd.is_finite() && res.cd > 0.2 && res.cd < 4.0, "cd={}", res.cd);
        assert!(res.cl.abs() < 0.2, "symmetric body cl={}", res.cl);
    }
}
