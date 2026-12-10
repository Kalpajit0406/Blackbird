//! GPU D3Q19 LBM driver (`blackbird-gpu::lbm`) with VRAM governor & MLUPS benchmark.
//! Uses single-buffer in-place Esoteric-Pull (Lehmann 2022, Computation 10(6):92)
//! with GPU-side initialization so 384^3 fits cleanly inside 5,000 MB on RTX 3050 6 GB.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{GpuError, block_on_ready, probe_gpu, request_compute_device, validate_lattice_budget};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LbmParams {
    nx: u32,
    ny: u32,
    nz: u32,
    step_parity: u32,
    omega: f32,
    body_fx: f32,
    u_lid: f32,
    _pad: f32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LbmGpuBenchResult {
    pub adapter_name: String,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub steps: u32,
    pub use_f16: bool,
    pub elapsed_ms: f64,
    pub mlups: f64,
}

/// Runs a D3Q19 LBM GPU benchmark on the active `wgpu` adapter, enforcing the VRAM governor.
pub fn run_lbm_gpu_bench(nx: u32, ny: u32, nz: u32, steps: u32) -> Result<LbmGpuBenchResult, GpuError> {
    run_lbm_gpu_bench_with_mode(nx, ny, nz, steps, false)
}

/// Runs a D3Q19 LBM GPU benchmark with optional `force_fp32` for FP16 vs FP32 comparison.
pub fn run_lbm_gpu_bench_with_mode(
    nx: u32,
    ny: u32,
    nz: u32,
    steps: u32,
    force_fp32: bool,
) -> Result<LbmGpuBenchResult, GpuError> {
    let report = probe_gpu()?;
    let use_f16 = report.supports_f16 && !force_fp32;
    // Single-buffer Esoteric-Pull: 55 B/cell in FP16, 96 B/cell in FP32
    let bytes_per_cell = if use_f16 { 55 } else { 96 };
    let _plan = validate_lattice_budget(nx as u64, ny as u64, nz as u64, bytes_per_cell)?;

    let instance = wgpu::Instance::default();
    let adapter = block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
    .map_err(|_| GpuError::NoAdapter)?;

    let (device, queue, _) = request_compute_device(&adapter)?;
    let n_cells = (nx as u64) * (ny as u64) * (nz as u64);
    let elem_bytes: u64 = if use_f16 { 2 } else { 4 };

    let buf_lo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lbm_f_lo"),
        size: 10 * n_cells * elem_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let buf_hi = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lbm_f_hi"),
        size: 9 * n_cells * elem_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let flag_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lbm_flags"),
        size: 4 * n_cells,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let uni_even = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lbm_params_even"),
        contents: bytemuck::bytes_of(&LbmParams {
            nx,
            ny,
            nz,
            step_parity: 0,
            omega: 1.2,
            body_fx: 0.0,
            u_lid: 0.05,
            _pad: 0.0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let uni_odd = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lbm_params_odd"),
        contents: bytemuck::bytes_of(&LbmParams {
            nx,
            ny,
            nz,
            step_parity: 1,
            omega: 1.2,
            body_fx: 0.0,
            u_lid: 0.05,
            _pad: 0.0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let shader_src = if use_f16 {
        include_str!("lbm_d3q19_f16.wgsl")
    } else {
        include_str!("lbm_d3q19.wgsl")
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lbm_d3q19_esoteric_pull"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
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
    let bg_even = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uni_even.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_lo.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_hi.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
        ],
    });
    let bg_odd = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uni_odd.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_lo.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_hi.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: flag_buf.as_entire_binding() },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let init_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lbm_init"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("init_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let step_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lbm_step"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let wg_size = if use_f16 { 128 } else { 64 };
    let total_wg = (n_cells as u32).div_ceil(wg_size);
    let wg_x = total_wg.min(65_535);
    let wg_y = total_wg.div_ceil(wg_x);

    // Initialize lattice on GPU before timing steps
    let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = init_enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&init_pipe);
        pass.set_bind_group(0, &bg_even, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    queue.submit([init_enc.finish()]);
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });

    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    for s in 0..steps {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&step_pipe);
        pass.set_bind_group(0, if s % 2 == 0 { &bg_even } else { &bg_odd }, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    queue.submit([enc.finish()]);
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mlups = ((n_cells as f64) * (steps as f64) / 1e6) / (elapsed_ms / 1000.0).max(1e-6);

    Ok(LbmGpuBenchResult {
        adapter_name: report.name,
        nx,
        ny,
        nz,
        steps,
        use_f16,
        elapsed_ms,
        mlups,
    })
}
