//! GPU (wgpu) + CPU fallback D3Q19 live cylinder vortex-shedding solver (`Phase L1`).

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::external_lbm::MAX_LATTICE_INLET_VELOCITY;
use crate::{GpuError, block_on_ready, probe_gpu, request_compute_device, validate_lattice_budget};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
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
    _pad3: f32,
}

#[derive(Debug, Clone)]
pub struct CylinderStepData {
    pub cd: f64,
    pub cl: f64,
    pub total_mass: f64,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
}

const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const OPP: [usize; 19] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17];
const W: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0, 0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];

fn build_cylinder_flags(nx: usize, ny: usize, nz: usize, cx: f64, cy: f64, r: f64) -> Vec<u32> {
    let mut flags = vec![0u32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = z * nx * ny + y * nx + x;
                if x == 0 {
                    flags[idx] = 2; // inlet
                } else if x == nx - 1 {
                    flags[idx] = 3; // outlet
                } else {
                    let dx = x as f64 - cx;
                    let dy = y as f64 - cy;
                    if dx * dx + dy * dy <= r * r {
                        flags[idx] = 1; // solid cylinder
                    }
                }
            }
        }
    }
    flags
}

pub enum CylinderBackend {
    Gpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipe: wgpu::ComputePipeline,
        bg_ab: wgpu::BindGroup,
        bg_ba: wgpu::BindGroup,
        uni_buf: wgpu::Buffer,
        macro_buf: wgpu::Buffer,
        mass_buf: wgpu::Buffer,
        readback_buf: wgpu::Buffer,
        adapter_name: String,
    },
    Cpu {
        f_in: Vec<f32>,
        f_out: Vec<f32>,
        // Persistent collide+stream scratch, allocated once. Reused every
        // substep: the old code allocated this ~9 MB buffer fresh per substep
        // (31,500 allocations over one live cylinder gate) and then copied it
        // back serially. Every cell's (populations, macroscopic) pair is fully
        // overwritten each substep (solid cells get mac = 0 explicitly), so
        // reuse is safe and bit-identical for the kernel output.
        next_vals: Vec<([f32; 19], [f32; 4])>,
    },
}

pub struct CylinderLbmStepper {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub cyl_cx: f64,
    pub cyl_cy: f64,
    pub cyl_diameter: f64,
    pub omega: f64,
    pub u_inlet: f64,
    pub step_index: usize,
    flags: Vec<u32>,
    backend: CylinderBackend,
}

impl CylinderLbmStepper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        cyl_cx: f64,
        cyl_cy: f64,
        cyl_radius: f64,
        re: f64,
        u_inlet: f64,
    ) -> Result<Self, GpuError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(GpuError::BadInput {
                field: "grid",
                message: format!(
                    "zero-size cylinder grid: nx={nx}, ny={ny}, nz={nz} must all be > 0"
                ),
            });
        }
        if !cyl_radius.is_finite() || cyl_radius <= 0.0 {
            return Err(GpuError::BadInput {
                field: "cyl_radius",
                message: format!("cylinder radius must be positive and finite, got {cyl_radius}"),
            });
        }
        if !u_inlet.is_finite() || u_inlet <= 0.0 || u_inlet > MAX_LATTICE_INLET_VELOCITY {
            return Err(GpuError::BadInput {
                field: "u_inlet",
                message: format!(
                    "inlet lattice velocity must be in (0, {MAX_LATTICE_INLET_VELOCITY}], got {u_inlet}"
                ),
            });
        }
        if !re.is_finite() || re <= 0.0 {
            return Err(GpuError::BadInput {
                field: "re",
                message: format!("Reynolds number must be positive and finite, got {re}"),
            });
        }
        let diam = 2.0 * cyl_radius + 1.0; // half-way bounce-back sits at r + 0.5
        let nu = u_inlet * diam / re;
        let omega = 1.0 / (3.0 * nu + 0.5);
        if omega > crate::external_lbm::FRAGILE_RELAXATION_RATE {
            tracing::warn!(
                omega,
                re,
                diam,
                "cylinder lattice relaxation rate is near the BGK limit; the run relies on the Smagorinsky eddy viscosity, so refine the grid or lower Re for a quantitative drag"
            );
        }
        let flags = build_cylinder_flags(nx, ny, nz, cyl_cx, cyl_cy, cyl_radius);
        let n_cells = nx * ny * nz;

        let mut f_init = vec![0.0_f32; 19 * n_cells];
        let uu = (1.5 * u_inlet * u_inlet) as f32;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = z * nx * ny + y * nx + x;
                    // Tiny asymmetric perturbation in wake to trigger natural vortex shedding cleanly
                    let pert = if flags[idx] == 0 && x > cyl_cx as usize && x < (cyl_cx as usize + 12) {
                        0.002 * ((y as f64 - cyl_cy) / cyl_radius).sin() as f32
                    } else {
                        0.0
                    };
                    let ux0 = if flags[idx] == 1 { 0.0 } else { u_inlet as f32 };
                    let uy0 = pert;
                    let uu0 = 1.5 * (ux0 * ux0 + uy0 * uy0);
                    for q in 0..19 {
                        let cu = CX[q] as f32 * ux0 + CY[q] as f32 * uy0;
                        let feq = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu0);
                        f_init[q * n_cells + idx] = if flags[idx] == 2 {
                            let cui = CX[q] as f32 * u_inlet as f32;
                            W[q] * (1.0 + 3.0 * cui + 4.5 * cui * cui - uu)
                        } else {
                            feq
                        };
                    }
                }
            }
        }

        let backend = match Self::try_init_gpu(
            nx,
            ny,
            nz,
            omega as f32,
            u_inlet as f32,
            cyl_cx as f32,
            cyl_cy as f32,
            cyl_radius as f32,
            &f_init,
            &flags,
        ) {
            Ok(gpu) => gpu,
            Err(GpuError::NoAdapter) => CylinderBackend::Cpu {
                f_in: f_init.clone(),
                f_out: f_init,
                next_vals: vec![([0.0_f32; 19], [0.0_f32; 4]); n_cells],
            },
            Err(e) => return Err(e),
        };

        Ok(Self {
            nx,
            ny,
            nz,
            cyl_cx,
            cyl_cy,
            cyl_diameter: diam,
            omega,
            u_inlet,
            step_index: 0,
            flags,
            backend,
        })
    }

    pub fn backend_label(&self) -> String {
        match &self.backend {
            CylinderBackend::Gpu { adapter_name, .. } => format!("GPU ({adapter_name})"),
            CylinderBackend::Cpu { .. } => "CPU Rayon fallback".to_string(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_init_gpu(
        nx: usize,
        ny: usize,
        nz: usize,
        omega: f32,
        u_inlet: f32,
        cyl_cx: f32,
        cyl_cy: f32,
        cyl_r: f32,
        f_init: &[f32],
        flags: &[u32],
    ) -> Result<CylinderBackend, GpuError> {
        let report = probe_gpu()?;
        let _plan = validate_lattice_budget(nx as u64, ny as u64, nz as u64, 93)?;

        let instance = wgpu::Instance::default();
        let adapter = block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|_| GpuError::NoAdapter)?;

        let (device, queue, _) = request_compute_device(&adapter)?;
        let n_cells = nx * ny * nz;

        let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cyl_lbm_a"),
            contents: bytemuck::cast_slice(f_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cyl_lbm_b"),
            size: std::mem::size_of_val(f_init) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cyl_flags"),
            contents: bytemuck::cast_slice(flags),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let macro_size = (n_cells * 16) as u64;
        let mass_size = (n_cells * 4) as u64;
        let macro_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cyl_macro"),
            size: macro_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mass_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cyl_mass"),
            size: mass_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cyl_readback"),
            size: macro_size + mass_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cyl_params"),
            contents: bytemuck::bytes_of(&CylParams {
                nx: nx as u32,
                ny: ny as u32,
                nz: nz as u32,
                _pad0: 0,
                omega,
                u_inlet,
                cyl_cx,
                cyl_cy,
                cyl_r,
                _pad1: 0.0,
                _pad2: 0.0,
                _pad3: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lbm_cylinder"),
            source: wgpu::ShaderSource::Wgsl(include_str!("lbm_cylinder.wgsl").into()),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bg_ab = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: macro_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mass_buf.as_entire_binding() },
            ],
        });
        let bg_ba = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: macro_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mass_buf.as_entire_binding() },
            ],
        });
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

        Ok(CylinderBackend::Gpu {
            device,
            queue,
            pipe,
            bg_ab,
            bg_ba,
            uni_buf,
            macro_buf,
            mass_buf,
            readback_buf,
            adapter_name: report.name,
        })
    }

    pub fn set_inlet_speed(&mut self, u_inlet: f64) {
        self.u_inlet = u_inlet;
        if let CylinderBackend::Gpu { queue, uni_buf, .. } = &self.backend {
            let p = CylParams {
                nx: self.nx as u32,
                ny: self.ny as u32,
                nz: self.nz as u32,
                _pad0: 0,
                omega: self.omega as f32,
                u_inlet: u_inlet as f32,
                cyl_cx: self.cyl_cx as f32,
                cyl_cy: self.cyl_cy as f32,
                cyl_r: (0.5 * self.cyl_diameter) as f32,
                _pad1: 0.0,
                _pad2: 0.0,
                _pad3: 0.0,
            };
            queue.write_buffer(uni_buf, 0, bytemuck::bytes_of(&p));
        }
    }

    /// Advances `n_substeps` LBM steps (fast GPU ping-pong) and reads back the
    /// mid-plane macroscopic `(ux, uy)` + momentum-exchange `(Cd, Cl)` on the last substep.
    pub fn step_n(&mut self, n_substeps: usize) -> CylinderStepData {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let n_cells = nx * ny * nz;
        let q_dyn = 0.5 * 1.0 * self.u_inlet * self.u_inlet * self.cyl_diameter * (nz as f64);

        match &mut self.backend {
            CylinderBackend::Gpu {
                device,
                queue,
                pipe,
                bg_ab,
                bg_ba,
                macro_buf,
                mass_buf,
                readback_buf,
                ..
            } => {
                let wg = (n_cells as u32).div_ceil(128);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                for _ in 0..n_substeps.max(1) {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, if self.step_index.is_multiple_of(2) { &*bg_ab } else { &*bg_ba }, &[]);
                    pass.dispatch_workgroups(wg, 1, 1);
                    self.step_index += 1;
                }
                let macro_bytes = (n_cells * 16) as u64;
                enc.copy_buffer_to_buffer(macro_buf, 0, readback_buf, 0, macro_bytes);
                enc.copy_buffer_to_buffer(mass_buf, 0, readback_buf, macro_bytes, (n_cells * 4) as u64);
                queue.submit(Some(enc.finish()));

                let slice = readback_buf.slice(..);
                slice.map_async(wgpu::MapMode::Read, |_| {});
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                let data = slice.get_mapped_range().expect("mapped range");
                let (macro_bytes_slice, rho_bytes_slice) = data.split_at(n_cells * 16);
                let vec4s: &[[f32; 4]] = bytemuck::cast_slice(macro_bytes_slice);
                let rhos: &[f32] = bytemuck::cast_slice(rho_bytes_slice);

                let mut ux = Vec::with_capacity(nx * ny);
                let mut uy = Vec::with_capacity(nx * ny);
                let mut fx_sum = 0.0_f64;
                let mut fy_sum = 0.0_f64;
                for (i, v) in vec4s.iter().enumerate() {
                    if i < nx * ny {
                        ux.push(v[0] as f64);
                        uy.push(v[1] as f64);
                    }
                    fx_sum += v[2] as f64;
                    fy_sum += v[3] as f64;
                }
                // Mass diagnostic: sum of density over non-solid cells, the
                // same quantity the CPU backend reports.
                let total_mass: f64 = rhos
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.flags[*i] != 1)
                    .map(|(_, &r)| r as f64)
                    .sum();
                drop(data);
                readback_buf.unmap();

                CylinderStepData {
                    cd: fx_sum / q_dyn.max(1e-12),
                    cl: fy_sum / q_dyn.max(1e-12),
                    total_mass,
                    ux,
                    uy,
                }
            }
            CylinderBackend::Cpu {
                f_in,
                f_out,
                next_vals,
            } => {
                let omega = self.omega as f32;
                let u_in = self.u_inlet as f32;
                let flags = &self.flags;
                let mut fx_sum = 0.0_f64;
                let mut fy_sum = 0.0_f64;
                let mut ux_out = vec![0.0_f64; nx * ny];
                let mut uy_out = vec![0.0_f64; nx * ny];
                let mut total_mass = 0.0_f64;

                for sub in 0..n_substeps.max(1) {
                    let is_last = sub + 1 == n_substeps.max(1);
                    // `next_vals` is the persistent scratch buffer (see the
                    // `Cpu` variant): no allocation per substep.
                    next_vals.par_iter_mut().enumerate().for_each(|(idx, (out_q, mac))| {
                        let flag = flags[idx];
                        let x = (idx % nx) as i32;
                        let y = ((idx / nx) % ny) as i32;
                        let z = (idx / (nx * ny)) as i32;
                        if flag == 1 {
                            *out_q = W;
                            // Required: `next_vals` is reused across substeps,
                            // so mac must be written explicitly here (a fresh
                            // allocation used to zero it for free).
                            *mac = [0.0; 4];
                            return;
                        }
                        if flag == 2 {
                            let uu = 1.5 * u_in * u_in;
                            for (q, wq) in W.iter().enumerate() {
                                let cu = CX[q] as f32 * u_in;
                                out_q[q] = wq * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                            }
                            *mac = [u_in, 0.0, 0.0, 0.0];
                            return;
                        }
                        if flag == 3 {
                            let prev_x = (x - 1).max(0) as usize;
                            let nb = (z as usize) * nx * ny + (y as usize) * nx + prev_x;
                            for q in 0..19 {
                                out_q[q] = f_in[q * n_cells + nb];
                            }
                            *mac = [u_in, 0.0, 0.0, 0.0];
                            return;
                        }
                        let mut f_loc = [0.0_f32; 19];
                        let mut rho = 0.0_f32;
                        let mut ux = 0.0_f32;
                        let mut uy = 0.0_f32;
                        let mut uz = 0.0_f32;
                        let mut fx_c = 0.0_f32;
                        let mut fy_c = 0.0_f32;
                        for q in 0..19 {
                            let nxi = (x - CX[q]).clamp(0, nx as i32 - 1) as usize;
                            let ny_raw = y - CY[q];
                            let nyi = ny_raw.clamp(0, ny as i32 - 1) as usize;
                            let mut q_pull = q;
                            if ny_raw < 0 || ny_raw >= ny as i32 {
                                for qq in 0..19 {
                                    if CX[qq] == CX[q] && CY[qq] == -CY[q] && CZ[qq] == CZ[q] {
                                        q_pull = qq;
                                        break;
                                    }
                                }
                            }
                            let nzi = (z - CZ[q]).rem_euclid(nz as i32) as usize;
                            let nb = nzi * nx * ny + nyi * nx + nxi;
                            let fq = if flags[nb] == 1 {
                                let f_hit = f_in[OPP[q] * n_cells + idx];
                                fx_c += 2.0 * f_hit * CX[OPP[q]] as f32;
                                fy_c += 2.0 * f_hit * CY[OPP[q]] as f32;
                                f_hit
                            } else {
                                f_in[q_pull * n_cells + nb]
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
                        for q in 0..19 {
                            let cu = CX[q] as f32 * ux + CY[q] as f32 * uy + CZ[q] as f32 * uz;
                            let feq = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                            out_q[q] = f_loc[q] - omega * (f_loc[q] - feq);
                        }
                        *mac = [ux, uy, fx_c, fy_c];
                    });

                    // Blocked transpose: process `next_vals` in ~1024-cell blocks so each
                    // block stays in cache across the 19 plane writes. Within a block the
                    // 19 planes run in parallel; blocks run in sequence.
                    const BLOCK: usize = 1024;
                    let mut start = 0;
                    while start < n_cells {
                        let end = (start + BLOCK).min(n_cells);
                        f_out.par_chunks_mut(n_cells).enumerate().for_each(|(q, plane)| {
                            for idx in start..end {
                                plane[idx] = next_vals[idx].0[q];
                            }
                        });
                        start = end;
                    }
                    if is_last {
                        // Parallel reductions for mass and momentum-exchange
                        // force. Summation order differs from the old serial
                        // loop, so results agree to ~1e-12 relative, well
                        // inside the St / Cd / Cl gate bands.
                        let (mass, fx, fy) = next_vals
                            .par_iter()
                            .enumerate()
                            .map(|(idx, (cell, mac))| {
                                let m = if flags[idx] != 1 {
                                    cell.iter().map(|&v| v as f64).sum::<f64>()
                                } else {
                                    0.0
                                };
                                (m, mac[2] as f64, mac[3] as f64)
                            })
                            .reduce(
                                || (0.0, 0.0, 0.0),
                                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
                            );
                        total_mass = mass;
                        fx_sum = fx;
                        fy_sum = fy;
                        // Mid-plane (z = 0) macroscopic velocities.
                        ux_out
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(idx, v)| *v = next_vals[idx].1[0] as f64);
                        uy_out
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(idx, v)| *v = next_vals[idx].1[1] as f64);
                    }
                    std::mem::swap(f_in, f_out);
                    self.step_index += 1;
                }

                CylinderStepData {
                    cd: fx_sum / q_dyn.max(1e-12),
                    cl: fy_sum / q_dyn.max(1e-12),
                    total_mass,
                    ux: ux_out,
                    uy: uy_out,
                }
            }
        }
    }
}
