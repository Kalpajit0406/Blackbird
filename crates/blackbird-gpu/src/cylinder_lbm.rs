//! GPU (wgpu) + CPU fallback D3Q19 live cylinder vortex-shedding solver (`Phase L1`).

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use blackbird_core::lattice::{MAX_LATTICE_SPEED, MIN_LATTICE_RHO};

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
    /// Density below which the shader leaves a cell at rest instead of
    /// dividing by it. Shared with the host through
    /// [`blackbird_core::lattice::MIN_LATTICE_RHO`] so the two cannot drift.
    rho_floor: f32,
}

/// One `step_n` result: the momentum-exchange force, the mid-plane velocity
/// slice, and the two numbers that say whether the lattice can be read at all.
#[derive(Debug, Clone)]
pub struct CylinderStepData {
    /// Momentum-exchange drag coefficient over the cylinder.
    pub cd: f64,
    /// Momentum-exchange lift coefficient over the cylinder.
    pub cl: f64,
    /// Sum of lattice density over the fluid cells (a mass diagnostic).
    pub total_mass: f64,
    /// `z = 0` plane, x component of lattice velocity.
    pub ux: Vec<f64>,
    /// `z = 0` plane, y component of lattice velocity.
    pub uy: Vec<f64>,
    /// Lowest fluid-cell density in the step that produced this result.
    ///
    /// A lattice is incompressible only while this stays near 1. `step_n`
    /// refuses a value at or below
    /// [`blackbird_core::lattice::MIN_LATTICE_RHO`] instead of returning a
    /// coefficient computed from a collapsed cell.
    pub min_rho: f64,
    /// Peak fluid-cell speed in the same step.
    ///
    /// Both backends report the speed they can measure: the CPU path uses
    /// `sqrt(ux^2 + uy^2 + uz^2)`, the GPU path `sqrt(ux^2 + uy^2)` because
    /// `uz` is not in the readback buffer. That is exact for the shipped
    /// `nz = 1` live slice, where the flow is two-dimensional.
    pub max_speed: f64,
}

/// The whole solved velocity field, every cell, all three components.
///
/// [`CylinderStepData`] carries only the `z = 0` slice, which is all the live
/// view needs. A Q-criterion from the full 3x3 velocity-gradient tensor needs
/// `u_z` and the `z` derivative too, so it is read from the whole field here.
/// Index order is `(z * ny + y) * nx + x`; a solid cell reports zero velocity.
#[derive(Debug, Clone)]
pub struct VelocityField3d {
    /// Cells along the streamwise axis.
    pub nx: usize,
    /// Cells across the stream.
    pub ny: usize,
    /// Cells along the extruded span.
    pub nz: usize,
    /// Streamwise lattice velocity, per cell.
    pub ux: Vec<f64>,
    /// Cross-stream lattice velocity, per cell.
    pub uy: Vec<f64>,
    /// Spanwise lattice velocity, per cell. The cylinder is extruded along `z`,
    /// so this is the component that measures whether the field really is
    /// spanwise invariant rather than merely assumed to be.
    pub uz: Vec<f64>,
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
        /// `mac[0..2]` = `(ux, uy)`, `mac[2..4]` = the momentum-exchange
        /// force, `mac[4]` = the density the collision used and `mac[5]` = `uz`.
        /// The last two are what let `step_n` report a collapse instead of
        /// dividing by a floor.
        next_vals: Vec<([f32; 19], [f32; 6])>,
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
        Self::build(nx, ny, nz, cyl_cx, cyl_cy, cyl_radius, re, u_inlet, false)
    }

    /// The same stepper on the CPU kernel only, with `u_z` readable.
    ///
    /// The GPU readback buffer carries `(u_x, u_y, f_x, f_y)` per cell, so the
    /// spanwise velocity is not on it: a full 3x3 Q-criterion cannot be formed
    /// from a GPU run without a second buffer and a shader change. The CPU
    /// kernel keeps the whole macroscopic state on the host, so this
    /// constructor exists for the callers that need a whole 3-D field.
    #[allow(clippy::too_many_arguments)]
    pub fn new_cpu_only(
        nx: usize,
        ny: usize,
        nz: usize,
        cyl_cx: f64,
        cyl_cy: f64,
        cyl_radius: f64,
        re: f64,
        u_inlet: f64,
    ) -> Result<Self, GpuError> {
        Self::build(nx, ny, nz, cyl_cx, cyl_cy, cyl_radius, re, u_inlet, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        nx: usize,
        ny: usize,
        nz: usize,
        cyl_cx: f64,
        cyl_cy: f64,
        cyl_radius: f64,
        re: f64,
        u_inlet: f64,
        cpu_only: bool,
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

        let backend = if cpu_only {
            CylinderBackend::Cpu {
                f_in: f_init.clone(),
                f_out: f_init,
                next_vals: vec![([0.0_f32; 19], [0.0_f32; 6]); n_cells],
            }
        } else {
            match Self::try_init_gpu(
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
                    next_vals: vec![([0.0_f32; 19], [0.0_f32; 6]); n_cells],
                },
                Err(e) => return Err(e),
            }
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

    /// Read every cell's velocity, all three components.
    ///
    /// The CPU kernel keeps the macroscopic state of the last substep in
    /// `next_vals`, so this is the field the solver just produced - not a
    /// reconstruction. The GPU path is refused by name rather than returning a
    /// field with a zero `u_z` that looks like a measurement: its readback
    /// buffer has no `u_z` slot.
    pub fn velocity_field_3d(&self) -> Result<VelocityField3d, GpuError> {
        match &self.backend {
            CylinderBackend::Cpu { next_vals, .. } => {
                let n = next_vals.len();
                let mut ux = Vec::with_capacity(n);
                let mut uy = Vec::with_capacity(n);
                let mut uz = Vec::with_capacity(n);
                for mac in next_vals.iter().map(|(_, m)| m) {
                    ux.push(mac[0] as f64);
                    uy.push(mac[1] as f64);
                    // Slot 5 is `u_z` (see the `*mac = [ux, uy, fx_c, fy_c, rho, uz]`
                    // assignment in the CPU kernel); 2 and 3 are the
                    // momentum-exchange force accumulators.
                    uz.push(mac[5] as f64);
                }
                Ok(VelocityField3d {
                    nx: self.nx,
                    ny: self.ny,
                    nz: self.nz,
                    ux,
                    uy,
                    uz,
                })
            }
            CylinderBackend::Gpu { adapter_name, .. } => Err(GpuError::BadInput {
                field: "backend",
                message: format!(
                    "the GPU readback buffer on {adapter_name} carries (u_x, u_y, f_x, f_y) \
                     per cell and no u_z, so a full 3-D velocity field cannot be read \
                     from it; use `new_cpu_only` for the 3-D Q-criterion"
                ),
            }),
        }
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
                rho_floor: MIN_LATTICE_RHO as f32,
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
                rho_floor: MIN_LATTICE_RHO as f32,
            };
            queue.write_buffer(uni_buf, 0, bytemuck::bytes_of(&p));
        }
    }

    /// Advances `n_substeps` LBM steps (fast GPU ping-pong) and reads back the
    /// mid-plane macroscopic `(ux, uy)`, the momentum-exchange `(Cd, Cl)` and
    /// the validity bounds on the last substep.
    ///
    /// Returns [`GpuError::Diverged`] when a fluid cell fell to
    /// [`MIN_LATTICE_RHO`] or the peak speed passed [`MAX_LATTICE_SPEED`].
    /// Before this check the CPU kernel divided every cell by `rho.max(1e-4)`,
    /// so a collapsed cell produced a huge velocity and a `Cd` from a lattice
    /// that no longer conserved mass — a plausible number from a broken state.
    pub fn step_n(&mut self, n_substeps: usize) -> Result<CylinderStepData, GpuError> {
        let data = self.step_n_raw(n_substeps);
        Self::check_lattice(self.step_index, data.min_rho, data.max_speed)?;
        Ok(data)
    }

    /// Refuses a step the lattice cannot support.
    fn check_lattice(step: usize, min_rho: f64, max_speed: f64) -> Result<(), GpuError> {
        let bad_density = !min_rho.is_finite() || min_rho <= MIN_LATTICE_RHO;
        let bad_speed = !max_speed.is_finite() || max_speed > MAX_LATTICE_SPEED;
        if bad_density || bad_speed {
            return Err(GpuError::Diverged {
                step,
                min_rho,
                max_speed,
            });
        }
        Ok(())
    }

    fn step_n_raw(&mut self, n_substeps: usize) -> CylinderStepData {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let n_cells = nx * ny * nz;
        let q_dyn = 0.5 * 1.0 * self.u_inlet * self.u_inlet * self.cyl_diameter * (nz as f64);
        debug_assert!(
            q_dyn > 0.0,
            "the reference dynamic pressure is positive by construction: \
             u_inlet = {}, diameter = {}, nz = {nz}",
            self.u_inlet,
            self.cyl_diameter
        );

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
                let mut max_speed = 0.0_f64;
                for (i, v) in vec4s.iter().enumerate() {
                    if i < nx * ny {
                        ux.push(v[0] as f64);
                        uy.push(v[1] as f64);
                    }
                    if self.flags[i] != 1 {
                        let speed =
                            ((v[0] as f64).powi(2) + (v[1] as f64).powi(2)).sqrt();
                        max_speed = max_speed.max(speed);
                    }
                    fx_sum += v[2] as f64;
                    fy_sum += v[3] as f64;
                }
                // Mass diagnostic and the density bound come from the same
                // readback: `rho_out` is the raw sum of populations the shader
                // wrote, so a collapsed cell shows up here even though the
                // shader left its velocity at rest.
                let mut total_mass = 0.0_f64;
                let mut min_rho = f64::INFINITY;
                for (i, &r) in rhos.iter().enumerate() {
                    if self.flags[i] == 1 {
                        continue;
                    }
                    let rho = r as f64;
                    total_mass += rho;
                    if rho < min_rho {
                        min_rho = rho;
                    }
                }
                drop(data);
                readback_buf.unmap();

                CylinderStepData {
                    // No floor on `q_dyn`: `u_inlet` is validated positive in
                    // `new`, the diameter is `2r + 1 > 0` and `nz > 0`, so the
                    // reference dynamic pressure is positive by construction --
                    // both step paths (GPU and CPU fallback) state it here. The
                    // old `.max(1e-12)` could never fire and would have reported a
                    // plausible coefficient for a zero reference area.
                    cd: fx_sum / q_dyn,
                    cl: fy_sum / q_dyn,
                    total_mass,
                    ux,
                    uy,
                    min_rho,
                    max_speed,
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
                let mut min_rho = f64::INFINITY;
                let mut max_speed = 0.0_f64;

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
                            *mac = [0.0; 6];
                            return;
                        }
                        if flag == 2 {
                            let uu = 1.5 * u_in * u_in;
                            for (q, wq) in W.iter().enumerate() {
                                let cu = CX[q] as f32 * u_in;
                                out_q[q] = wq * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                            }
                            *mac = [u_in, 0.0, 0.0, 0.0, 1.0, 0.0];
                            return;
                        }
                        if flag == 3 {
                            let prev_x = (x - 1).max(0) as usize;
                            let nb = (z as usize) * nx * ny + (y as usize) * nx + prev_x;
                            for q in 0..19 {
                                out_q[q] = f_in[q * n_cells + nb];
                            }
                            *mac = [u_in, 0.0, 0.0, 0.0, 1.0, 0.0];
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
                        // A collapsed cell is left at rest, never rescaled.
                        // `rho.max(1e-4)` turned a `1e-20` cell into a `1e16`
                        // velocity, so one bad cell reported an enormous drag
                        // instead of a divergence.
                        if rho.is_finite() && rho > MIN_LATTICE_RHO as f32 {
                            let inv_rho = 1.0 / rho;
                            ux *= inv_rho;
                            uy *= inv_rho;
                            uz *= inv_rho;
                        } else {
                            ux = 0.0;
                            uy = 0.0;
                            uz = 0.0;
                        }
                        let uu = 1.5 * (ux * ux + uy * uy + uz * uz);
                        for q in 0..19 {
                            let cu = CX[q] as f32 * ux + CY[q] as f32 * uy + CZ[q] as f32 * uz;
                            let feq = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu);
                            out_q[q] = f_loc[q] - omega * (f_loc[q] - feq);
                        }
                        *mac = [ux, uy, fx_c, fy_c, rho, uz];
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
                        let (mass, fx, fy, lo, hi) = next_vals
                            .par_iter()
                            .enumerate()
                            .map(|(idx, (cell, mac))| {
                                if flags[idx] == 1 {
                                    // A solid cell carries no fluid, so it has
                                    // no density to bound.
                                    return (0.0, 0.0, 0.0, f64::INFINITY, 0.0);
                                }
                                let m = cell.iter().map(|&v| v as f64).sum::<f64>();
                                let speed = ((mac[0] as f64).powi(2)
                                    + (mac[1] as f64).powi(2)
                                    + (mac[5] as f64).powi(2))
                                .sqrt();
                                (m, mac[2] as f64, mac[3] as f64, m, speed)
                            })
                            .reduce(
                                || (0.0, 0.0, 0.0, f64::INFINITY, 0.0),
                                |a, b| {
                                    (
                                        a.0 + b.0,
                                        a.1 + b.1,
                                        a.2 + b.2,
                                        a.3.min(b.3),
                                        a.4.max(b.4),
                                    )
                                },
                            );
                        total_mass = mass;
                        fx_sum = fx;
                        fy_sum = fy;
                        min_rho = lo;
                        max_speed = hi;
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
                    // No floor on `q_dyn`: `u_inlet` is validated positive in
                    // `new`, the diameter is `2r + 1 > 0` and `nz > 0`, so the
                    // reference dynamic pressure is positive by construction --
                    // both step paths (GPU and CPU fallback) state it here. The
                    // old `.max(1e-12)` could never fire and would have reported a
                    // plausible coefficient for a zero reference area.
                    cd: fx_sum / q_dyn,
                    cl: fy_sum / q_dyn,
                    total_mass,
                    ux: ux_out,
                    uy: uy_out,
                    min_rho,
                    max_speed,
                }
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_core::lattice::{MAX_LATTICE_SPEED, MIN_LATTICE_RHO};

    /// A CPU-backed stepper, built the same way `new` builds its fallback.
    /// `new` prefers the GPU, and a unit gate must not depend on an adapter
    /// being present (or on a dispatch per assertion).
    fn cpu_stepper(
        nx: usize,
        ny: usize,
        nz: usize,
        r: f64,
        u_inlet: f64,
    ) -> CylinderLbmStepper {
        let cx = (nx as f64) * 0.25;
        let cy = (ny as f64) * 0.5;
        let diam = 2.0 * r + 1.0;
        let nu = u_inlet * diam / 100.0;
        let omega = 1.0 / (3.0 * nu + 0.5);
        let flags = build_cylinder_flags(nx, ny, nz, cx, cy, r);
        let n_cells = nx * ny * nz;
        let mut f_init = vec![0.0_f32; 19 * n_cells];
        let uu = (1.5 * u_inlet * u_inlet) as f32;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = z * nx * ny + y * nx + x;
                    let ux0 = if flags[idx] == 1 { 0.0 } else { u_inlet as f32 };
                    let uu0 = 1.5 * ux0 * ux0;
                    for q in 0..19 {
                        let cui = CX[q] as f32 * u_inlet as f32;
                        f_init[q * n_cells + idx] = if flags[idx] == 2 {
                            W[q] * (1.0 + 3.0 * cui + 4.5 * cui * cui - uu)
                        } else {
                            let cu = CX[q] as f32 * ux0;
                            W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - uu0)
                        };
                    }
                }
            }
        }
        CylinderLbmStepper {
            nx,
            ny,
            nz,
            cyl_cx: cx,
            cyl_cy: cy,
            cyl_diameter: diam,
            omega,
            u_inlet,
            step_index: 0,
            flags,
            backend: CylinderBackend::Cpu {
                f_in: f_init.clone(),
                f_out: f_init,
                next_vals: vec![([0.0_f32; 19], [0.0_f32; 6]); n_cells],
            },
        }
    }

    /// The same floor and speed bound the CPU solver uses, applied to a step
    /// that reported them. Before this, `step_n` returned a `Cd` from a lattice
    /// in which a cell had lost its mass.
    #[test]
    fn a_collapsed_cylinder_cell_is_refused_not_reported_as_drag() {
        let (nx, ny, r, u_inlet) = (48_usize, 32_usize, 4.0_f64, 0.05_f64);
        let mut stepper = cpu_stepper(nx, ny, 1, r, u_inlet);

        // A healthy start: density stays near 1 and the speed stays well below
        // the BGK band, so the step is accepted and the bounds are reported.
        let ok = stepper.step_n(3).expect("a fresh cylinder lattice is valid");
        // This grid is deliberately tiny (the cylinder blocks ~19 % of the
        // channel), so the density dips a few percent within three steps. The
        // bound under test is "nowhere near the 1e-2 collapse floor", not a
        // precise incompressibility figure — that belongs to the settled
        // cylinder gate on a resolved grid.
        assert!(
            ok.min_rho > 0.8 && ok.min_rho < 1.2,
            "min_rho must stay near 1, got {}",
            ok.min_rho
        );
        assert!(
            ok.max_speed < MAX_LATTICE_SPEED,
            "peak speed must stay inside the BGK band, got {}",
            ok.max_speed
        );
        assert!(ok.cd.is_finite() && ok.cl.is_finite());

        // Now drain the interior. Collapse everything past the first few
        // columns so the collapse cannot be refilled by the inlet in one step.
        let mut drained = cpu_stepper(nx, ny, 1, r, u_inlet);
        let n_cells = nx * ny;
        if let CylinderBackend::Cpu { f_in, .. } = &mut drained.backend {
            for y in 0..ny {
                for x in 4..nx {
                    let idx = y * nx + x;
                    if drained.flags[idx] == 1 {
                        continue;
                    }
                    for q in 0..19 {
                        f_in[q * n_cells + idx] = 1.0e-8;
                    }
                }
            }
        }

        // The raw step must report the collapse and leave the drained cells at
        // rest. The old `1.0 / rho.max(1e-4)` reported a speed of order 1e4
        // here - a drag coefficient from nothing. Two different checks:
        //  * a cell surrounded by collapsed cells is exactly at rest, because
        //    the guard skips the division instead of rescaling it;
        //  * the whole step stays finite. The first fluid column still samples
        //    the (healthy) inlet, so it sees a truncated population set and a
        //    velocity of order one - which is itself why the step is refused.
        let raw = drained.step_n_raw(1);
        assert!(
            raw.min_rho < MIN_LATTICE_RHO,
            "the drained cells must be visible in min_rho, got {}",
            raw.min_rho
        );
        let y_mid = ny / 2;
        for x in 10..nx - 2 {
            let idx = y_mid * nx + x;
            assert_eq!(
                raw.ux[idx], 0.0,
                "a collapsed cell at x={x} must be left at rest, got {}",
                raw.ux[idx]
            );
            assert_eq!(raw.uy[idx], 0.0, "collapsed cell at x={x} has a y velocity");
        }
        assert!(
            raw.ux.iter().all(|v| v.is_finite()) && raw.uy.iter().all(|v| v.is_finite()),
            "the reported slice must stay finite"
        );
        assert!(
            raw.max_speed.is_finite() && raw.max_speed < 2.0,
            "a collapsed field must not produce an amplified speed: {}",
            raw.max_speed
        );

        // `step_n` refuses it, naming the step, the density and the floor.
        let err = drained
            .step_n(1)
            .expect_err("a collapsed lattice is not a drag measurement");
        let msg = err.to_string();
        assert!(msg.contains("lattice diverged"), "{msg}");
        assert!(msg.contains("density"), "{msg}");
        assert!(
            matches!(err, GpuError::Diverged { min_rho, .. } if min_rho < MIN_LATTICE_RHO),
            "{msg}"
        );
    }

    /// The bounds are one shared definition, not a per-crate copy: the GPU
    /// stepper, the CPU fallback and the CPU solver must refuse at the same
    /// density. A mismatch here is what let the cylinder divide by `1e-4`
    /// while the channel solver refused at `1e-2`.
    #[test]
    fn the_cylinder_uses_the_shared_lattice_bounds() {
        assert_eq!(MIN_LATTICE_RHO, 1.0e-2);
        assert_eq!(MAX_LATTICE_SPEED, 0.3);
        // A healthy step is accepted; one below the floor or above the band is
        // not, and the boundary itself counts as a collapse (a cell exactly at
        // the floor has already lost 99 % of its mass).
        assert!(CylinderLbmStepper::check_lattice(10, 1.0, 0.1).is_ok());
        assert!(CylinderLbmStepper::check_lattice(10, MIN_LATTICE_RHO * 0.5, 0.1).is_err());
        assert!(CylinderLbmStepper::check_lattice(10, MIN_LATTICE_RHO, 0.1).is_err());
        assert!(CylinderLbmStepper::check_lattice(10, 1.0, MAX_LATTICE_SPEED * 1.5).is_err());
        assert!(CylinderLbmStepper::check_lattice(10, f64::NAN, 0.1).is_err());
        assert!(CylinderLbmStepper::check_lattice(10, 1.0, f64::INFINITY).is_err());
        let err = CylinderLbmStepper::check_lattice(7, 1.0e-9, 0.2).unwrap_err();
        assert!(err.to_string().contains("step 7"), "{err}");
    }
}
