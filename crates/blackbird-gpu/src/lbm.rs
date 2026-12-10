//! GPU D3Q19 LBM driver (`blackbird-gpu::lbm`) with VRAM governor & MLUPS benchmark.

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

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

const W19: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];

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
    // Ping-pong storage + staging init headroom: 2 * 19 * (2B or 4B) + 4B flags + staging
    let bytes_per_cell = if use_f16 { 100 } else { 196 };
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
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);

    let mut f_init = vec![0.0_f32; 19 * n_cells];
    for (q, w) in W19.iter().enumerate() {
        let off = q * n_cells;
        f_init[off..off + n_cells].fill(*w);
    }
    let mut flags = vec![0u32; n_cells];
    for z in 0..nz as usize {
        for x in 0..nx as usize {
            flags[z * (nx as usize * ny as usize) + x] = 1;
            flags[z * (nx as usize * ny as usize) + (ny as usize - 1) * nx as usize + x] = 2;
        }
    }

    let (buf_a, buf_b) = if use_f16 {
        let f_init_f16: Vec<u16> = f_init.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let ba = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_a_f16"),
            contents: bytemuck::cast_slice(&f_init_f16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lbm_b_f16"),
            size: (f_init_f16.len() * 2) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (ba, bb)
    } else {
        let ba = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_a_f32"),
            contents: bytemuck::cast_slice(&f_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lbm_b_f32"),
            size: (f_init.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (ba, bb)
    };
    let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lbm_flags"),
        contents: bytemuck::cast_slice(&flags),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lbm_params"),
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

    let shader_src = if use_f16 {
        include_str!("lbm_d3q19_f16.wgsl")
    } else {
        include_str!("lbm_d3q19.wgsl")
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lbm_d3q19"),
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

    let wg_size = if use_f16 { 128 } else { 64 };
    let total_wg = (n_cells as u32).div_ceil(wg_size);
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
    queue.submit(Some(enc.finish()));
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mlups = (n_cells as f64 * steps as f64) / (elapsed_ms * 1000.0);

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
