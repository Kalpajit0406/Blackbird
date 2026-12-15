//! Multi-tier GPU & CPU compute backend (`blackbird-gpu`):
//! - Enumerates all `wgpu` adapters and ranks Discrete > Integrated > Virtual > Cpu > Other
//! - Supports `WGPU_ADAPTER_NAME` override and `force_fallback_adapter` (lavapipe)
//! - Queries `SHADER_F16` at runtime with automatic FP32 fallback
//! - Queries OS memory pool (nvidia-smi / system RAM) for `VramBudget`
//! - Includes a `rayon`-parallel CPU fallback path and WGSL parity check

pub mod cylinder_lbm;
pub mod external_lbm;
pub mod job4_forces;
pub mod job4_mesh;
pub mod job4_moving;
pub mod job4_units;
pub mod job5_blocked;
pub mod job5_particles;
pub mod job6_scale;
pub mod job7_geometry;
pub mod kernel;
pub mod lbm;
pub mod verify;
pub use cylinder_lbm::{CylinderLbmStepper, CylinderStepData, VelocityField3d};
pub use lbm::{
    LbmCase, LbmCheckpoint, LbmCollision, LbmFieldResult, LbmGpuBenchResult, TRT_MAGIC_LAMBDA,
    run_lbm_case, run_lbm_case_cancellable, run_lbm_case_checkpointed,
    run_lbm_case_checkpointed_cancellable, run_lbm_case_from_checkpoint,
    run_lbm_case_from_checkpoint_cancellable, run_lbm_gpu_bench,
    run_lbm_gpu_bench_cancellable, run_lbm_gpu_bench_opts, run_lbm_gpu_bench_with_mode,
    trt_collide_pair, trt_omega_minus,
};
pub use external_lbm::voxelize_mesh_to_grid;
pub use job4_mesh::sphere_mesh;
pub use job7_geometry::{
    marching_cubes_mesh, mesh_signed_volume, mesh_total_area, voxelize_mesh_gpu,
};
pub use job5_particles::{q_criterion_2d, q_criterion_3d, q_isosurface_cells};
pub use kernel::{
    KernelBudgetBound, KernelBudgetRefusal, KernelDispatchOutput, KernelDispatchRequest,
    check_kernel_budget, dispatch_kernel, kernel_dispatch_bytes,
    MAX_KERNEL_WORKGROUPS_PER_DIM,
};
pub use verify::verify_tier;

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use blackbird_core::{AllocationPlan, GovernorError, HardwareTier, VramBudget};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::info;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no suitable GPU adapter found via wgpu")]
    NoAdapter,
    #[error("wgpu device request failed: {0}")]
    DeviceRequest(String),
    #[error("invalid `{field}`: {message}")]
    BadInput {
        /// Name of the offending field, so the caller knows what to change.
        field: &'static str,
        /// What is wrong and how to fix it.
        message: String,
    },
    #[error(
        "lattice diverged at step {step}: a fluid cell fell to density {min_rho:.3e} \
         (floor {floor:.0e}) with peak speed {max_speed:.3e}; density is no longer \
         conserved there, so this is not a flow solution - lower the inlet speed, raise \
         the resolution, or restart the run",
        floor = blackbird_core::lattice::MIN_LATTICE_RHO
    )]
    Diverged {
        /// Step index the state was measured at.
        step: usize,
        /// Lowest fluid-cell density found in that step.
        min_rho: f64,
        /// Peak fluid-cell speed found in that step.
        max_speed: f64,
    },
    /// The caller's `CancelToken` fired. CPU step loops stop between
    /// steps; GPU step ranges run in bounded submitted chunks
    /// (~100 ms each, see `lbm::GpuChunkPlanner`), so at most the
    /// chunk in flight finishes on the device and its result is
    /// discarded. No coefficients/throughput are returned for a
    /// cancelled run.
    #[error("LBM run cancelled: {0}")]
    Cancelled(String),
    #[error(transparent)]
    Governor(#[from] GovernorError),
    /// A mod `gpu_kernel` dispatch needs more GPU memory than its
    /// per-extension allowance or the governor ceiling permits. Refused
    /// before any adapter, device or buffer exists.
    #[error("{0}")]
    KernelBudgetExceeded(Box<kernel::KernelBudgetRefusal>),
    #[error(transparent)]
    Mesh(#[from] crate::job4_mesh::MeshError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterCandidate {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub rank: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterReport {
    pub chosen_tier: HardwareTier,
    pub selection_reason: String,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub supports_f16: bool,
    pub storage_bytes_per_cell: u64,
    pub max_buffer_size_bytes: u64,
    pub max_storage_buffer_binding_size_bytes: u64,
    pub max_compute_invocations_per_workgroup: u32,
    pub recommended_chunk_mib: u64,
    pub os_pool_mb: u64,
    pub governor_limit_mb: u64,
    /// Where `os_pool_mb` came from, so a planning figure is never mistaken for
    /// a measurement of this card.
    pub vram_source: VramSource,
    pub candidates: Vec<AdapterCandidate>,
}

/// Where the governor's VRAM figure came from.
///
/// `wgpu` does not report total VRAM for any backend, so the only measured
/// route is the vendor tool (`nvidia-smi`). This used to be silent:
/// `query_nvidia_vram_mb().unwrap_or(5_233)` handed *every* discrete card the
/// RTX 3050's 5,233 MB, so on an AMD or Intel Arc card `gpu-info` and `tier`
/// printed a VRAM number that was not the card's, and the hard ceiling was
/// wrong in whichever direction the real card differed from 6 GB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramSource {
    /// Read from `nvidia-smi`.
    MeasuredNvidiaSmi,
    /// Stated by the person running it in `BLACKBIRD_VRAM_MB`.
    DeclaredByUser,
    /// Not measured. wgpu exposes no VRAM total and no vendor tool answered, so
    /// the governor is planning against the reference card's figure. Set
    /// `BLACKBIRD_VRAM_MB` to the real number to change it.
    AssumedReferenceCard,
    /// Not a discrete card: the pool is system RAM, which *is* measured.
    SystemRam,
    /// Not a discrete card, and the system RAM could not be measured either, so
    /// the pool is [`ASSUMED_SYSTEM_RAM_MB`] -- a planning figure, not this
    /// machine's memory. Reported as such so a budget is never mistaken for a
    /// measurement.
    AssumedSystemRam,
}

pub fn block_on_ready<F: Future>(mut fut: F) -> F::Output {
    fn noop(_: *const ()) {}
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VTABLE)
    }
    const VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut pinned = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn rank_device_type(dt: wgpu::DeviceType, prefer_low_power: bool) -> u8 {
    match dt {
        wgpu::DeviceType::DiscreteGpu => if prefer_low_power { 1 } else { 0 },
        wgpu::DeviceType::IntegratedGpu => if prefer_low_power { 0 } else { 1 },
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        wgpu::DeviceType::Other => 4,
    }
}

fn tier_for_device_type(dt: wgpu::DeviceType) -> HardwareTier {
    match dt {
        wgpu::DeviceType::DiscreteGpu => HardwareTier::DiscreteGpu,
        wgpu::DeviceType::IntegratedGpu => HardwareTier::IntegratedGpu,
        wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu => HardwareTier::SoftwareFallback,
        wgpu::DeviceType::Other => HardwareTier::CpuFallback,
    }
}

/// Format a GPU probe report as exactly one banner line.
pub fn tier_banner(report: &GpuAdapterReport) -> String {
    let adapter_name: String = report
        .name
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let (tier, note) = match report.chosen_tier {
        HardwareTier::DiscreteGpu => ("discrete_gpu", "live LBM available"),
        HardwareTier::IntegratedGpu => ("integrated_gpu", "live LBM available"),
        HardwareTier::CpuFallback => ("cpu_fallback", "CPU fallback, live LBM on CPU"),
        HardwareTier::SoftwareFallback => {
            ("software_fallback", "software fallback, live LBM on CPU")
        }
    };
    let fp16 = if report.supports_f16 { "yes" } else { "no" };
    let vram = match report.vram_source {
        VramSource::AssumedReferenceCard => format!(
            "{} MB budget assumed, not measured; set {VRAM_ENV_VAR} to your card's VRAM",
            report.governor_limit_mb
        ),
        VramSource::DeclaredByUser => format!(
            "{} MB budget from {VRAM_ENV_VAR}",
            report.governor_limit_mb
        ),
        VramSource::AssumedSystemRam => format!(
            "{} MB budget from an assumed {ASSUMED_SYSTEM_RAM_MB} MB of system RAM that \
             could not be measured",
            report.governor_limit_mb
        ),
        VramSource::MeasuredNvidiaSmi | VramSource::SystemRam => {
            format!("{} MB budget", report.governor_limit_mb)
        }
    };
    format!(
        "Tier: {} - {} ({vram}, FP16 {}) - {}",
        tier, adapter_name, fp16, note
    )
}

/// System RAM used for planning when this machine's memory cannot be read, MB.
///
/// A planning figure, not a measurement. It is what `query_system_ram_mb`
/// returns `None` for; the report then carries `VramSource::AssumedSystemRam`
/// so a budget derived from it is labelled as assumed.
pub const ASSUMED_SYSTEM_RAM_MB: u64 = 16_384;

/// Queries OS system RAM [MB] without external crates.
///
/// `None` when the OS would not answer. It used to return 16,384 in that case,
/// which is indistinguishable from a machine that really has 16 GiB: the report
/// said `VramSource::SystemRam` ("which *is* measured") and budgeted a quarter of
/// a number nobody measured.
pub fn query_system_ram_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return Some(kb / 1024);
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1MB",
            ])
            .output()
        {
            if out.status.success() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    if let Ok(mb) = s.trim().parse::<f64>() {
                        // Below 512 MB is a failed query, not a machine: the
                        // command line can report a truncated number.
                        if mb > 512.0 {
                            return Some(mb as u64);
                        }
                    }
                }
            }
        }
    }
    None
}

/// The environment variable a person sets to state their card's VRAM.
pub const VRAM_ENV_VAR: &str = "BLACKBIRD_VRAM_MB";

/// Resolve the VRAM figure for a discrete card, naming where it came from.
///
/// Order: an explicit `BLACKBIRD_VRAM_MB`, then `nvidia-smi`, then the
/// reference-card planning figure marked as assumed.
pub fn resolve_discrete_vram_mb() -> (u64, VramSource) {
    resolve_vram_from(
        std::env::var(VRAM_ENV_VAR).ok().as_deref(),
        query_nvidia_vram_mb(),
    )
}

/// The pure part of [`resolve_discrete_vram_mb`], so the precedence is testable
/// without mutating the process environment.
pub fn resolve_vram_from(env: Option<&str>, smi: Option<u64>) -> (u64, VramSource) {
    if let Some(raw) = env {
        if let Ok(mb) = raw.trim().parse::<u64>() {
            if mb > 0 {
                return (mb, VramSource::DeclaredByUser);
            }
        }
    }
    if let Some(mb) = smi {
        if mb > 0 {
            return (mb, VramSource::MeasuredNvidiaSmi);
        }
    }
    (
        blackbird_core::governor::DEFAULT_USABLE_VRAM_MB,
        VramSource::AssumedReferenceCard,
    )
}

/// Queries discrete NVIDIA VRAM [MB] via `nvidia-smi` when available.
pub fn query_nvidia_vram_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    s.lines().next()?.trim().parse::<u64>().ok()
}

/// Probes all `wgpu` adapters, ranks them, checks `SHADER_F16`, and returns the active tier report.
pub fn probe_gpu() -> Result<GpuAdapterReport, GpuError> {
    probe_gpu_with_options(false)
}

pub fn probe_gpu_with_options(prefer_low_power: bool) -> Result<GpuAdapterReport, GpuError> {
    let instance = wgpu::Instance::default();
    let adapters = block_on_ready(instance.enumerate_adapters(wgpu::Backends::all()));
    let env_override = std::env::var("WGPU_ADAPTER_NAME").ok();

    let mut candidates = Vec::new();
    let mut ranked: Vec<(u8, usize, &wgpu::Adapter)> = Vec::new();
    for (idx, a) in adapters.iter().enumerate() {
        let info = a.get_info();
        let rank = rank_device_type(info.device_type, prefer_low_power);
        candidates.push(AdapterCandidate {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor_id: info.vendor,
            device_id: info.device,
            rank,
        });
        ranked.push((rank, idx, a));
    }
    ranked.sort_by_key(|(r, idx, _)| (*r, *idx));

    let chosen_adapter = if let Some(ref target) = env_override {
        adapters
            .into_iter()
            .find(|a| a.get_info().name.to_ascii_lowercase().contains(&target.to_ascii_lowercase()))
    } else if let Some((_, best_idx, _)) = ranked.first() {
        let best_idx = *best_idx;
        adapters.into_iter().nth(best_idx)
    } else {
        None
    };

    let chosen_adapter = match chosen_adapter {
        Some(a) => Some(a),
        None => block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
        .ok(),
    };

    let (sys_ram_mb, sys_ram_source) = match query_system_ram_mb() {
        Some(mb) => (mb, VramSource::SystemRam),
        None => (ASSUMED_SYSTEM_RAM_MB, VramSource::AssumedSystemRam),
    };

    let Some(adapter) = chosen_adapter else {
        let budget = VramBudget::for_cpu_fallback(sys_ram_mb);
        return Ok(GpuAdapterReport {
            chosen_tier: HardwareTier::CpuFallback,
            selection_reason: "No wgpu hardware or software adapter available; using rayon CPU fallback".to_string(),
            name: "CPU (rayon)".to_string(),
            backend: "Cpu".to_string(),
            device_type: "Cpu".to_string(),
            driver: "std/rayon".to_string(),
            driver_info: "".to_string(),
            supports_f16: false,
            storage_bytes_per_cell: 96,
            max_buffer_size_bytes: 0,
            max_storage_buffer_binding_size_bytes: 0,
            max_compute_invocations_per_workgroup: 0,
            recommended_chunk_mib: 256,
            os_pool_mb: sys_ram_mb,
            governor_limit_mb: budget.hard_limit_mb,
            vram_source: sys_ram_source,
            candidates,
        });
    };

    let info = adapter.get_info();
    let limits = adapter.limits();
    let supports_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
    let tier = tier_for_device_type(info.device_type);

    let (os_pool_mb, budget, vram_source) = match tier {
        HardwareTier::DiscreteGpu => {
            let (vram, source) = resolve_discrete_vram_mb();
            (vram, VramBudget::for_discrete_gpu(vram), source)
        }
        HardwareTier::IntegratedGpu => (
            sys_ram_mb,
            VramBudget::for_integrated_gpu(sys_ram_mb, limits.max_storage_buffer_binding_size),
            sys_ram_source,
        ),
        HardwareTier::SoftwareFallback => (
            sys_ram_mb,
            VramBudget::for_software_fallback(limits.max_storage_buffer_binding_size),
            sys_ram_source,
        ),
        HardwareTier::CpuFallback => (
            sys_ram_mb,
            VramBudget::for_cpu_fallback(sys_ram_mb),
            sys_ram_source,
        ),
    };

    let reason = if let Some(target) = env_override {
        format!("Matched WGPU_ADAPTER_NAME='{target}' ({:?}, f16={supports_f16})", info.device_type)
    } else {
        format!(
            "Selected top-ranked adapter ({:?} over {} candidates, f16={supports_f16})",
            info.device_type,
            candidates.len()
        )
    };
    info!(adapter = %info.name, ?tier, supports_f16, "{reason}");

    let recommended_chunk_mib = if limits.max_storage_buffer_binding_size >= 1024 * 1024 * 1024 {
        1024
    } else {
        (limits.max_storage_buffer_binding_size / (1024 * 1024)).min(256)
    };

    Ok(GpuAdapterReport {
        chosen_tier: tier,
        selection_reason: reason,
        name: info.name,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: info.driver,
        driver_info: info.driver_info,
        supports_f16,
        storage_bytes_per_cell: if supports_f16 { 55 } else { 96 },
        max_buffer_size_bytes: limits.max_buffer_size,
        max_storage_buffer_binding_size_bytes: limits.max_storage_buffer_binding_size,
        max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
        recommended_chunk_mib,
        os_pool_mb,
        governor_limit_mb: budget.hard_limit_mb,
        vram_source,
        candidates,
    })
}

/// Requests a `wgpu::Device` trying `SHADER_F16` first, then falling back to default features.
pub fn request_compute_device(
    adapter: &wgpu::Adapter,
) -> Result<(wgpu::Device, wgpu::Queue, bool), GpuError> {
    let limits = adapter.limits();
    if adapter.features().contains(wgpu::Features::SHADER_F16) {
        if let Ok((dev, q)) = block_on_ready(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("blackbird_compute_f16"),
            required_features: wgpu::Features::SHADER_F16,
            required_limits: limits.clone(),
            ..Default::default()
        })) {
            return Ok((dev, q, true));
        }
    }
    let (dev, q) = block_on_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("blackbird_compute_f32"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
    .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;
    Ok((dev, q, false))
}

/// Validates a planned 3D LBM lattice against the tier's VRAM/memory governor.
pub fn validate_lattice_budget(
    nx: u64,
    ny: u64,
    nz: u64,
    bytes_per_cell: u64,
) -> Result<AllocationPlan, GpuError> {
    let budget = match probe_gpu() {
        Ok(rep) => match rep.chosen_tier {
            HardwareTier::DiscreteGpu => VramBudget::default(),
            HardwareTier::IntegratedGpu => {
                VramBudget::for_integrated_gpu(rep.os_pool_mb, rep.max_storage_buffer_binding_size_bytes)
            }
            HardwareTier::SoftwareFallback => {
                VramBudget::for_software_fallback(rep.max_storage_buffer_binding_size_bytes)
            }
            HardwareTier::CpuFallback => VramBudget::for_cpu_fallback(rep.os_pool_mb),
        },
        Err(_) => VramBudget::default(),
    };
    Ok(budget.check_lattice(nx, ny, nz, bytes_per_cell)?)
}

/// Runs a rayon-parallel CPU relaxation/diffusion kernel on a 3D lattice (parity reference).
pub fn cpu_relax_step(src: &[f32], omega: f32) -> Vec<f32> {
    src.par_iter()
        .map(|&v| v * (1.0 - omega) + omega * 0.5)
        .collect()
}

/// Runs the matching WGSL compute kernel on the active `wgpu` device (for GPU/lavapipe parity).
pub fn gpu_relax_step(src: &[f32], omega: f32) -> Result<Vec<f32>, GpuError> {
    use wgpu::util::DeviceExt;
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
    let wgsl = r#"
        @group(0) @binding(0) var<storage, read> src: array<f32>;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @group(0) @binding(2) var<uniform> omega: vec4<f32>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let i = gid.x;
            if (i < arrayLength(&src)) {
                let v = src[i];
                dst[i] = v * (1.0 - omega.x) + omega.x * 0.5;
            }
        }
    "#;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("relax_parity"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });

    let src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("src"),
        contents: bytemuck::cast_slice(src),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let byte_len = (src.len() * 4) as u64;
    let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dst"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("omega"),
        contents: bytemuck::cast_slice(&[omega, 0.0, 0.0, 0.0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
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
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: src_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: dst_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: uni_buf.as_entire_binding() },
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

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((src.len() as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&dst_buf, 0, &read_buf, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let slice = read_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;
    let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    read_buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_system_ram_mb_returns_the_measured_total() {
        // Regression: the Linux branch returned the bare `u64` instead
        // of `Some(...)`, so the whole crate failed to compile (E0308)
        // and every dependent crate with it. The value must be the
        // measured total, not the assumed 16 GiB planning figure, and
        // it must agree with /proc/meminfo.
        let mb = query_system_ram_mb().expect("the OS answers the RAM query");
        assert!(mb >= 512, "a measured total below 512 MB is a failed query: {mb}");
        // The two platforms are separated by `cfg` rather than an early
        // `return`: a `return` inside a `cfg` block leaves the code after it
        // unreachable on the other platform, which is a clippy error under
        // `-D warnings` and made `--all-targets` red on Windows.
        #[cfg(not(target_os = "linux"))]
        {
            // Windows has no /proc/meminfo; the measured-total check is
            // the >= 512 MB gate above plus a repeat-read agreement.
            assert_eq!(
                mb,
                query_system_ram_mb().expect("second RAM query"),
                "repeat RAM query must agree"
            );
        }
        #[cfg(target_os = "linux")]
        {
            let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap();
            let total_kb: u64 = meminfo
                .lines()
                .find_map(|l| l.strip_prefix("MemTotal:"))
                .and_then(|r| r.split_whitespace().next())
                .and_then(|s| s.parse().ok())
                .expect("MemTotal line");
            assert_eq!(mb, total_kb / 1024, "must be MemTotal in MB");
        }
    }

    #[test]
    fn cpu_and_gpu_relax_match_within_fp32_eps() {
        let input: Vec<f32> = (0..4096).map(|i| (i as f32) * 0.001).collect();
        let cpu = cpu_relax_step(&input, 0.8);
        if let Ok(gpu) = gpu_relax_step(&input, 0.8) {
            for (c, g) in cpu.iter().zip(gpu.iter()) {
                assert!((c - g).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn tier_banner_discrete_exact() {
        let report = GpuAdapterReport {
            chosen_tier: HardwareTier::DiscreteGpu,
            selection_reason: "test".to_string(),
            name: "NVIDIA GeForce RTX 3050 Laptop GPU".to_string(),
            backend: "Vulkan".to_string(),
            device_type: "DiscreteGpu".to_string(),
            driver: "test".to_string(),
            driver_info: "".to_string(),
            supports_f16: true,
            storage_bytes_per_cell: 96,
            max_buffer_size_bytes: 0,
            max_storage_buffer_binding_size_bytes: 0,
            max_compute_invocations_per_workgroup: 0,
            recommended_chunk_mib: 256,
            os_pool_mb: 5233,
            governor_limit_mb: 5000,
            vram_source: VramSource::MeasuredNvidiaSmi,
            candidates: vec![],
        };
        let banner = tier_banner(&report);
        assert_eq!(
            banner,
            "Tier: discrete_gpu - NVIDIA GeForce RTX 3050 Laptop GPU (5000 MB budget, FP16 yes) - live LBM available"
        );
        assert_eq!(tier_banner(&report), tier_banner(&report));
        assert!(!banner.contains('\n'));
        assert!(!banner.contains('\r'));
        assert!(!banner.is_empty());
    }

    #[test]
    fn an_unmeasured_card_is_named_in_the_banner_instead_of_borrowing_the_reference() {
        // Every discrete card used to get `query_nvidia_vram_mb().unwrap_or(5_233)`,
        // so an AMD or Intel Arc card was planned against an RTX 3050's 5,233 MB
        // with nothing in the report saying so. The banner now says which figure
        // it is holding.
        let mut report = GpuAdapterReport {
            chosen_tier: HardwareTier::DiscreteGpu,
            selection_reason: "test".to_string(),
            name: "AMD Radeon RX 7900".to_string(),
            backend: "Vulkan".to_string(),
            device_type: "DiscreteGpu".to_string(),
            driver: "test".to_string(),
            driver_info: "".to_string(),
            supports_f16: true,
            storage_bytes_per_cell: 96,
            max_buffer_size_bytes: 0,
            max_storage_buffer_binding_size_bytes: 0,
            max_compute_invocations_per_workgroup: 0,
            recommended_chunk_mib: 256,
            os_pool_mb: 5233,
            governor_limit_mb: 5000,
            vram_source: VramSource::AssumedReferenceCard,
            candidates: vec![],
        };
        let banner = tier_banner(&report);
        assert!(
            banner.contains("assumed, not measured"),
            "an unmeasured budget must say so: {banner}"
        );
        assert!(
            banner.contains(VRAM_ENV_VAR),
            "the banner must name the variable that fixes it: {banner}"
        );
        assert!(!banner.contains('\n'));

        // A measured card does not carry the warning.
        report.vram_source = VramSource::MeasuredNvidiaSmi;
        let banner = tier_banner(&report);
        assert!(!banner.contains("assumed"), "{banner}");
        assert!(banner.contains("5000 MB budget"), "{banner}");

        // A user-declared figure says where it came from.
        report.vram_source = VramSource::DeclaredByUser;
        let banner = tier_banner(&report);
        assert!(banner.contains(VRAM_ENV_VAR), "{banner}");
    }

    #[test]
    fn vram_precedence_prefers_the_declared_and_never_invents_a_measurement() {
        // Explicit beats the vendor tool.
        assert_eq!(
            resolve_vram_from(Some("24576"), Some(5233)),
            (24576, VramSource::DeclaredByUser)
        );
        // A measured card is used when nothing is declared.
        assert_eq!(
            resolve_vram_from(None, Some(8_192)),
            (8_192, VramSource::MeasuredNvidiaSmi)
        );
        // Junk in the variable falls through rather than becoming a budget.
        assert_eq!(
            resolve_vram_from(Some("lots"), Some(8_192)),
            (8_192, VramSource::MeasuredNvidiaSmi)
        );
        assert_eq!(
            resolve_vram_from(Some("0"), None),
            (
                blackbird_core::governor::DEFAULT_USABLE_VRAM_MB,
                VramSource::AssumedReferenceCard
            )
        );
        // Nothing measured is labelled assumed, not measured.
        assert_eq!(
            resolve_vram_from(None, None).1,
            VramSource::AssumedReferenceCard
        );
        // The vendor tool reporting zero (a broken driver) is not a measurement.
        assert_eq!(
            resolve_vram_from(None, Some(0)).1,
            VramSource::AssumedReferenceCard
        );
    }

    #[test]
    fn a_measured_card_gets_its_own_ceiling_not_the_reference_cards() {
        // The function takes the card's ADVERTISED total (what `nvidia-smi`
        // reports), and applies the reference card's two reservations to it, so
        // the documented pair comes out exactly: 6,144 MiB advertised ->
        // 5,233 MB usable -> 5,000 MB hard ceiling. Passing the total straight
        // through would give this 6 GB card 5,870 MB, i.e. 430 MB into the
        // compositor's memory.
        let reference = VramBudget::for_discrete_gpu(
            blackbird_core::governor::DEFAULT_TOTAL_VRAM_MB,
        );
        assert_eq!(reference.usable_vram_mb, 5_233);
        assert_eq!(
            reference.hard_limit_mb, 5_000,
            "the published ceiling must not move for the documented card"
        );
        assert!(reference.hard_limit_mb < reference.usable_vram_mb);

        // A larger card scales instead of inheriting 5,000 MB.
        let big = VramBudget::for_discrete_gpu(24_576);
        assert_eq!(big.usable_vram_mb, 20_932);
        assert!(
            big.hard_limit_mb > 19_000,
            "a 24 GB card must not be capped at the 6 GB card's ceiling: {}",
            big.hard_limit_mb
        );
        assert!(big.hard_limit_mb <= big.usable_vram_mb);

        // A smaller card scales down, and still has room to run something.
        let small = VramBudget::for_discrete_gpu(4_096);
        assert!(small.usable_vram_mb < 4_096);
        assert!(small.hard_limit_mb > 0);
        assert!(small.hard_limit_mb < 4_096);

        // Zero is not a card: fall back to the reference rather than a 0 MB budget.
        assert_eq!(
            VramBudget::for_discrete_gpu(0).hard_limit_mb,
            VramBudget::default().hard_limit_mb
        );
    }

    #[test]
    fn tier_banner_cpu_fallback_exact() {
        let report = GpuAdapterReport {
            chosen_tier: HardwareTier::CpuFallback,
            selection_reason: "test".to_string(),
            name: "CPU (rayon)".to_string(),
            backend: "Vulkan".to_string(),
            device_type: "DiscreteGpu".to_string(),
            driver: "test".to_string(),
            driver_info: "".to_string(),
            supports_f16: false,
            storage_bytes_per_cell: 96,
            max_buffer_size_bytes: 0,
            max_storage_buffer_binding_size_bytes: 0,
            max_compute_invocations_per_workgroup: 0,
            recommended_chunk_mib: 256,
            os_pool_mb: 16384,
            governor_limit_mb: 1024,
            vram_source: VramSource::SystemRam,
            candidates: vec![],
        };
        let banner = tier_banner(&report);
        assert_eq!(
            banner,
            "Tier: cpu_fallback - CPU (rayon) (1024 MB budget, FP16 no) - CPU fallback, live LBM on CPU"
        );
        assert_eq!(tier_banner(&report), tier_banner(&report));
        assert!(!banner.contains('\n'));
        assert!(!banner.contains('\r'));
        assert!(!banner.is_empty());
    }
}
