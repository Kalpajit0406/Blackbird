//! Job 5 blocked two-way coupling runner (original clean-room code).
//! The GPU runs a block of steps with a per-cell Guo force at the
//! particle cell. Between blocks the host reads the local fluid
//! velocity back, updates the point particle (Stokes drag form from
//! `job5_particles`), and writes the equal/opposite reaction force
//! into fresh uniform buffers for the next block. Guo et al. (2002)
//! public literature gives the force term form. When coupling is off,
//! the hot path never changes (couple_on = 0).

use crate::job5_particles::CoupledParticle;
use crate::lbm::{LbmCase, LbmCollision};
use crate::{GpuError, validate_lattice_budget};
use wgpu::util::DeviceExt;

pub struct CoupledRunResult {
    pub adapter_name: String,
    pub ux_at_cell_start: f64,
    pub ux_at_cell_end: f64,
    pub ux_neighbour_end: f64,
    pub particle_vel_final: [f64; 3],
    pub particle_impulse_final: [f64; 3],
    pub fluid_impulse_injected: [f64; 3],
    /// Change in the lattice's own momentum, summed over fluid cells, between
    /// the first block boundary and the final state. This is the measured
    /// response to the injected impulse plus whatever the boundaries and the
    /// driving body force did over the run.
    pub fluid_momentum_change_lbm: [f64; 3],
    /// `|injected - sum(block average * block)|` for the host-side coupling.
    /// An arithmetic identity on the block averaging, not a fluid momentum
    /// balance: it can only catch a bookkeeping slip, never a physics error.
    pub block_impulse_accounting_residual: f64,
    pub max_speed: f64,
    pub finite: bool,
}

/// Run `total_steps` in blocks of `block_steps`. The particle sits at
/// cell `(px, py, pz)`; its reaction force is applied there every step.
/// With `coupled = false` the block force stays zero (control run).
pub fn run_blocked_coupled_case(
    case_steps: u32,
    block_steps: u32,
    coupled: bool,
) -> Result<CoupledRunResult, GpuError> {
    let (nx, ny, nz) = (16u32, 12u32, 4u32);
    let flags = LbmCase::channel_flags(nx, ny, nz);
    let mut case = LbmCase::new(nx, ny, nz, case_steps, flags);
    case.omega = 1.2;
    case.body_fx = 2e-6;
    case.force_fp32 = true;
    case.collision = LbmCollision::Srt;

    let n_cells = (nx * ny * nz) as u64;
    let _plan = validate_lattice_budget(nx as u64, ny as u64, nz as u64, 96)?;
    crate::probe_gpu()?;

    let instance = wgpu::Instance::default();
    let adapter = crate::block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;
    let adapter_name = adapter.get_info().name.clone();
    let (device, queue, _) = crate::request_compute_device(&adapter)?;

    // Particle at the domain centre cell.
    let (px, py, pz) = (8u32, 6u32, 2u32);
    let cell_idx = pz * nx * ny + py * nx + px;
    let mut particle = CoupledParticle::new([px as f64, py as f64, pz as f64], 1.5, 1.0);
    let nu_lbm = (1.0 / case.omega - 0.5) / 3.0;

    let buf_lo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coupled_f_lo"),
        size: 10 * n_cells * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_hi = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coupled_f_hi"),
        size: 9 * n_cells * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("coupled_flags"),
        contents: bytemuck::cast_slice(&case.flags),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coupled"),
        source: wgpu::ShaderSource::Wgsl(include_str!("lbm_d3q19.wgsl").into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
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
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let init_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("coupled_init"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("init_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let step_entry = if coupled { "main_coupled" } else { "main" };
    let step_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("coupled_step"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some(step_entry),
        compilation_options: Default::default(),
        cache: None,
    });

    // Resolved once, before any buffer is created: a TRT case whose
    // antisymmetric rate cannot be derived is an error, not an SRT run with a
    // TRT label.
    let omega_minus = crate::lbm::trt_omega_minus_for_case(&case)?;
    let make_uni = |parity: u32, force: [f32; 3], on: u32| {
        crate::lbm::make_params_for_coupled(&case, omega_minus, parity, cell_idx, force, on)
    };
    let mk_bg = |u: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_lo.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_hi.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
            ],
        })
    };
    let mk_uni_buf = |parity: u32, force: [f32; 3], on: u32| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coupled_params"),
            contents: bytemuck::bytes_of(&make_uni(parity, force, on)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    };

    let wg_size: u32 = 64;
    let total_wg = (n_cells as u32).div_ceil(wg_size);
    let wg_x = total_wg.min(65_535);
    let wg_y = total_wg.div_ceil(wg_x);

    // Init at rest parity 0, coupling off.
    let uni_init = mk_uni_buf(0, [0.0; 3], 0);
    let bg_init = mk_bg(&uni_init);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&init_pipe);
        pass.set_bind_group(0, &bg_init, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    queue.submit([enc.finish()]);
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let readback_field = |device: &wgpu::Device, queue: &wgpu::Queue| -> Vec<f32> {
        let readback = |buf: &wgpu::Buffer, n_elems: u64| -> Vec<f32> {
            let stage = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("coupled_readback"),
                size: n_elems * 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            e.copy_buffer_to_buffer(buf, 0, &stage, 0, n_elems * 4);
            queue.submit([e.finish()]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let slice = stage.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().expect("map callback").expect("map read");
            let view = slice.get_mapped_range().expect("mapped range");
            let out: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
            drop(view);
            stage.unmap();
            out
        };
        let mut f = vec![0.0_f32; 19 * n_cells as usize];
        let nc = n_cells as usize;
        let lo = readback(&buf_lo, 10 * n_cells);
        let hi = readback(&buf_hi, 9 * n_cells);
        for q in 0..19 {
            for idx in 0..nc {
                f[q * nc + idx] = if q < 10 { lo[q * nc + idx] } else { hi[(q - 10) * nc + idx] };
            }
        }
        f
    };

    // A collapsed cell (rho below the shared lattice bound) is not a fast cell.
    // `1.0 / rho.max(1e-6)` used to turn a rho = 1e-20 cell into a 1e14 velocity
    // that was still finite, so the run reported a huge `max_speed` as a
    // measurement instead of a divergence. The collapsed cells are counted here
    // and the run is refused at the end.
    let collapsed = std::cell::Cell::new(0usize);
    let moments_at = |f: &[f32], idx: usize, parity_odd: bool| -> (f64, [f64; 3]) {
        const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
        const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
        const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
        let nc = n_cells as usize;
        let mut rho = 0.0_f64;
        let mut j = [0.0_f64; 3];
        for q in 0..19 {
            let sq = if parity_odd && q > 0 {
                if q % 2 == 1 { q + 1 } else { q - 1 }
            } else {
                q
            };
            let v = f[sq * nc + idx] as f64;
            rho += v;
            j[0] += v * CX[q] as f64;
            j[1] += v * CY[q] as f64;
            j[2] += v * CZ[q] as f64;
        }
        if !(rho.is_finite() && rho >= blackbird_core::lattice::MIN_LATTICE_RHO) {
            collapsed.set(collapsed.get() + 1);
            // Left at rest, exactly as the CPU and GPU channel solvers do: a
            // collapsed cell has no velocity, it is not divided through.
            return (rho, [0.0; 3]);
        }
        let ir = 1.0 / rho;
        (rho, [j[0] * ir, j[1] * ir, j[2] * ir])
    };

    let mut step_global: u32 = 0;
    let mut ux_start = 0.0_f64;
    let mut fluid_impulse_injected = [0.0_f64; 3];
    let mut momentum_first: Option<[f64; 3]> = None;
    let mut max_speed = 0.0_f64;
    let mut finite = true;

    // Lattice momentum summed over non-solid cells, in lattice units.
    let fluid_momentum = |f: &[f32], odd: bool| -> [f64; 3] {
        let mut m = [0.0_f64; 3];
        for idx in 0..n_cells as usize {
            if case.flags[idx] == 1 || case.flags[idx] == 2 {
                continue;
            }
            let (rho, u) = moments_at(f, idx, odd);
            for i in 0..3 {
                m[i] += rho * u[i];
            }
        }
        m
    };

    while step_global < case_steps {
        let block = block_steps.min(case_steps - step_global);
        // Force for this block from the current particle state. The fluid
        // velocity used is from the previous readback (first block: rest).
        let u_f = if step_global == 0 {
            [0.0_f64; 3]
        } else {
            let f = readback_field(&device, &queue);
            let odd = step_global % 2 == 1;
            let (_rho, u) = moments_at(&f, cell_idx as usize, odd);
            if step_global == block_steps {
                ux_start = u[0];
                momentum_first = Some(fluid_momentum(&f, odd));
            }
            u
        };
        // Advance the particle one lattice step at a time over the block
        // (fluid velocity frozen per block). The fluid impulse booked by
        // step() is the exact reaction impulse; the GPU force for the
        // block is its per-step average, so injected == booked.
        let force_on_fluid = if coupled {
            let before = particle.fluid_impulse;
            for _ in 0..block {
                let _ = particle.step(u_f, nu_lbm, 1.0, [0.0; 3], 1.0);
            }
            let mut fr = [0.0_f64; 3];
            for i in 0..3 {
                fr[i] = (particle.fluid_impulse[i] - before[i]) / block.max(1) as f64;
            }
            fr
        } else {
            [0.0_f64; 3]
        };
        if coupled {
            for i in 0..3 {
                fluid_impulse_injected[i] += force_on_fluid[i] * block as f64;
            }
        }

        let on: u32 = if coupled { 1 } else { 0 };
        let f32_force = [
            force_on_fluid[0] as f32,
            force_on_fluid[1] as f32,
            force_on_fluid[2] as f32,
        ];
        let uni_even = mk_uni_buf(0, f32_force, on);
        let uni_odd = mk_uni_buf(1, f32_force, on);
        let bg_even = mk_bg(&uni_even);
        let bg_odd = mk_bg(&uni_odd);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for s in 0..block {
            let par = ((step_global + s) % 2) as usize;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&step_pipe);
            pass.set_bind_group(0, if par == 0 { &bg_even } else { &bg_odd }, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        step_global += block;
    }

    let f_final = readback_field(&device, &queue);
    let odd_final = step_global % 2 == 1;
    let (_rho, u_cell) = moments_at(&f_final, cell_idx as usize, odd_final);
    let nbx = cell_idx as usize + 2;
    let (_rho2, u_nb) = moments_at(&f_final, nbx, odd_final);
    for idx in 0..n_cells as usize {
        if case.flags[idx] == 1 || case.flags[idx] == 2 {
            continue;
        }
        let (_r, u) = moments_at(&f_final, idx, odd_final);
        let sp = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        if !sp.is_finite() {
            finite = false;
        }
        max_speed = max_speed.max(sp);
    }

    // Host-side coupling accounting: what the block-average scheme injected
    // versus what the particle booked. Same quantity, so this only catches a
    // bookkeeping slip; the measured fluid response is `fluid_momentum_change`.
    let residual = (0..3)
        .map(|i| (fluid_impulse_injected[i] - particle.fluid_impulse[i]).abs())
        .fold(0.0_f64, f64::max);
    let momentum_last = fluid_momentum(&f_final, odd_final);
    let fluid_momentum_change_lbm = match momentum_first {
        Some(first) => [
            momentum_last[0] - first[0],
            momentum_last[1] - first[1],
            momentum_last[2] - first[2],
        ],
        None => [0.0; 3],
    };

    let collapsed_total = collapsed.get();
    if collapsed_total > 0 {
        // A collapsed cell is a divergence, not a fast cell: report it rather
        // than hand back a run whose `max_speed` is a division by nothing.
        return Err(GpuError::Diverged {
            step: step_global as usize,
            min_rho: blackbird_core::lattice::MIN_LATTICE_RHO,
            max_speed,
        });
    }

    Ok(CoupledRunResult {
        adapter_name,
        ux_at_cell_start: ux_start,
        ux_at_cell_end: u_cell[0],
        ux_neighbour_end: u_nb[0],
        particle_vel_final: particle.vel,
        particle_impulse_final: particle.particle_impulse,
        fluid_impulse_injected,
        fluid_momentum_change_lbm,
        block_impulse_accounting_residual: residual,
        max_speed,
        finite: finite && particle.vel.iter().all(|v| v.is_finite()),
    })
}
