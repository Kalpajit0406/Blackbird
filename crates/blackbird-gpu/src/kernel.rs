//! Dispatch of a mod-supplied WGSL compute kernel under the VRAM governor.
//!
//! A `gpu_kernel` capability is validated at load (see `blackbird-ext-host`'s
//! `declarative.rs`); this module is the other half: the set of buffers a
//! dispatch needs is computed and checked against the per-extension allowance
//! and the governor's hard ceiling **before** an adapter, device or buffer is
//! created, then the kernel runs on `wgpu`.
//!
//! # Binding contract
//!
//! A kernel dispatched here binds three resources in group 0:
//!
//! - `@binding(0)` — `var<storage, read> src: array<f32>;` the input (length `n`),
//! - `@binding(1)` — `var<storage, read_write> dst: array<f32>;` the output (length `n`),
//! - `@binding(2)` — `var<uniform> params: vec4<f32>;` four scalar parameters.
//!
//! The dispatch grid is given in workgroups; a workgroup's shape is declared
//! inside the WGSL (`@workgroup_size(...)`) as WGSL requires.
//!
//! # Budget
//!
//! The allocation is three `f32` buffers of `n` elements (input, output and
//! the host readback staging buffer) plus the 16-byte uniform: `12n + 16`
//! bytes ([`kernel_dispatch_bytes`]). The effective ceiling is the smaller of
//! the extension's own allowance (`InvokeContext::vram_limit_bytes`, default
//! 256 MiB from `blackbird-ext-host`) and the governor's remaining hard limit
//! (the sealed 5,000 MB ceiling on the reference card). A request past either
//! is refused with the requested, limit and shortfall sizes and the name of
//! the bound that stopped it — before anything is allocated.

use blackbird_core::VramBudget;
use serde::{Deserialize, Serialize};

use crate::{block_on_ready, request_compute_device, GpuError};

/// Largest dispatch-grid dimension per axis accepted by WebGPU's default
/// `max_compute_workgroups_per_dimension` limit; larger grids refuse by name
/// instead of reaching a device validation error.
pub const MAX_KERNEL_WORKGROUPS_PER_DIM: u32 = 65_535;

/// Which ceiling refused a kernel dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelBudgetBound {
    /// The extension's own `vram_budget_mb` (default 256 MiB).
    Extension,
    /// The governor's hard limit (5,000 MB on the reference card, less
    /// anything already tracked).
    Governor,
}

impl KernelBudgetBound {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Extension => "per-extension",
            Self::Governor => "governor",
        }
    }
}

/// A kernel dispatch that would exceed its VRAM allowance.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelBudgetRefusal {
    /// Capability address, e.g. `gpu_kernel:user.pack.k`.
    pub address: String,
    pub requested_bytes: u64,
    pub limit_bytes: u64,
    pub shortfall_bytes: u64,
    pub extension_limit_bytes: u64,
    pub governor_limit_bytes: u64,
    pub bound: KernelBudgetBound,
}

impl std::fmt::Display for KernelBudgetRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        write!(
            f,
            "kernel `{}` needs {:.2} MB, over the {} limit of {:.2} MB (per-extension {:.2} MB, \
             governor {:.2} MB): shortfall {:.2} MB; nothing was allocated",
            self.address,
            mb(self.requested_bytes),
            self.bound.as_str(),
            mb(self.limit_bytes),
            mb(self.extension_limit_bytes),
            mb(self.governor_limit_bytes),
            mb(self.shortfall_bytes),
        )
    }
}

/// GPU bytes a dispatch of `len` `f32` elements needs: input `len*4`, output
/// `len*4`, host readback `len*4`, and the 16-byte uniform `params`.
///
/// Returns `None` when the count would overflow `u64` (an absurd length is
/// refused before the arithmetic wraps).
pub fn kernel_dispatch_bytes(len: usize) -> Option<u64> {
    let floats = u64::try_from(len).ok()?;
    floats.checked_mul(12)?.checked_add(16)
}

/// Checks a kernel dispatch against the per-extension allowance and the
/// governor's remaining hard limit. Pure arithmetic: nothing is allocated.
///
/// Returns the admitted byte count or a [`GpuError::KernelBudgetExceeded`]
/// naming the address, the bound that stopped it and the shortfall.
pub fn check_kernel_budget(
    address: &str,
    requested_bytes: u64,
    extension_limit_bytes: u64,
    governor: &VramBudget,
) -> Result<u64, GpuError> {
    let governor_limit_bytes = governor.limit_bytes();
    let (limit_bytes, bound) = if extension_limit_bytes <= governor_limit_bytes {
        (extension_limit_bytes, KernelBudgetBound::Extension)
    } else {
        (governor_limit_bytes, KernelBudgetBound::Governor)
    };
    if requested_bytes > limit_bytes {
        return Err(GpuError::KernelBudgetExceeded(Box::new(
            KernelBudgetRefusal {
                address: address.to_string(),
                requested_bytes,
                limit_bytes,
                shortfall_bytes: requested_bytes - limit_bytes,
                extension_limit_bytes,
                governor_limit_bytes,
                bound,
            },
        )));
    }
    Ok(requested_bytes)
}

/// One mod kernel dispatch.
#[derive(Debug, Clone)]
pub struct KernelDispatchRequest<'a> {
    /// Capability address named in refusals, e.g. `gpu_kernel:user.pack.k`.
    pub address: &'a str,
    /// Validated WGSL source.
    pub wgsl: &'a str,
    /// Compute entry point inside `wgsl`.
    pub entry_point: &'a str,
    /// Dispatch grid in workgroups (`[x, y, z]`).
    pub workgroups: [u32; 3],
    /// Binding 0 input; also the output length.
    pub input: &'a [f32],
    /// Binding 2 uniform `vec4<f32>`.
    pub params: [f32; 4],
    /// The extension's VRAM allowance (default 256 MiB).
    pub extension_limit_bytes: u64,
}

/// What a dispatch produced.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelDispatchOutput {
    /// Binding 1 contents copied back to the host.
    pub output: Vec<f32>,
    /// Bytes admitted and allocated for the dispatch.
    pub bytes_allocated: u64,
    pub workgroups: [u32; 3],
    /// Adapter the kernel ran on.
    pub adapter: String,
}

fn validate_wgsl(source: &str, entry_point: &str) -> Result<(), GpuError> {
    if entry_point.is_empty() {
        return Err(GpuError::BadInput {
            field: "entry_point",
            message: "the entry point name is empty: name the `@compute` function in the \
                      kernel's WGSL"
                .to_string(),
        });
    }
    let module = naga::front::wgsl::parse_str(source).map_err(|e| GpuError::BadInput {
        field: "wgsl",
        message: format!("WGSL does not parse: {}", e.emit_to_string(source)),
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).map_err(|e| GpuError::BadInput {
        field: "wgsl",
        message: format!("WGSL does not validate: {:?}", e.as_inner()),
    })?;
    if !module.entry_points.iter().any(|ep| ep.name == entry_point) {
        let found = if module.entry_points.is_empty() {
            "none".to_string()
        } else {
            module
                .entry_points
                .iter()
                .map(|ep| ep.name.clone())
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(GpuError::BadInput {
            field: "entry_point",
            message: format!(
                "no entry point named `{entry_point}` in the kernel's WGSL (found: {found})"
            ),
        });
    }
    Ok(())
}

/// Validates a kernel and dispatches it on the active `wgpu` device.
///
/// Order is deliberate: input checks, WGSL validation and the budget check all
/// run before the adapter is requested and before any buffer exists, so an
/// over-budget or malformed kernel refuses without allocating GPU memory.
pub fn dispatch_kernel(
    request: &KernelDispatchRequest<'_>,
    governor: &VramBudget,
) -> Result<KernelDispatchOutput, GpuError> {
    if request.input.is_empty() {
        return Err(GpuError::BadInput {
            field: "input",
            message: "the input is empty: a dispatch needs at least one f32 element".to_string(),
        });
    }
    for (i, v) in request.input.iter().enumerate() {
        if !v.is_finite() {
            return Err(GpuError::BadInput {
                field: "input",
                message: format!("input[{i}] is {v}: every input value must be finite"),
            });
        }
    }
    for (i, v) in request.params.iter().enumerate() {
        if !v.is_finite() {
            return Err(GpuError::BadInput {
                field: "params",
                message: format!("params[{i}] is {v}: every parameter must be finite"),
            });
        }
    }
    if let Some(axis) = request.workgroups.iter().position(|&g| g == 0) {
        return Err(GpuError::BadInput {
            field: "workgroups",
            message: format!("workgroups[{axis}] is 0: a zero-sized dispatch runs nothing"),
        });
    }
    if let Some((axis, g)) = request
        .workgroups
        .iter()
        .enumerate()
        .find(|(_, g)| **g > MAX_KERNEL_WORKGROUPS_PER_DIM)
    {
        return Err(GpuError::BadInput {
            field: "workgroups",
            message: format!(
                "workgroups[{axis}] is {g}, past the {MAX_KERNEL_WORKGROUPS_PER_DIM} workgroup \
                 per-dimension limit"
            ),
        });
    }
    validate_wgsl(request.wgsl, request.entry_point)?;

    let bytes = kernel_dispatch_bytes(request.input.len()).ok_or(GpuError::BadInput {
        field: "input",
        message: format!(
            "input length {} overflows the byte count for its GPU buffers",
            request.input.len()
        ),
    })?;
    let bytes_allocated =
        check_kernel_budget(request.address, bytes, request.extension_limit_bytes, governor)?;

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
    let adapter_name = adapter.get_info().name;
    let (device, queue, _) = request_compute_device(&adapter)?;

    use wgpu::util::DeviceExt;
    let byte_len = (request.input.len() * 4) as u64;

    let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(request.address),
        source: wgpu::ShaderSource::Wgsl(request.wgsl.into()),
    });
    let src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("kernel_src"),
        contents: bytemuck::cast_slice(request.input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("kernel_dst"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("kernel_read"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("kernel_params"),
        contents: bytemuck::cast_slice(&request.params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("kernel_bgl"),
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
        label: Some("kernel_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: dst_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uni_buf.as_entire_binding(),
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("kernel_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(request.address),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some(request.entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    let scope_error = block_on_ready(error_scope.pop());
    if let Some(err) = scope_error {
        return Err(GpuError::DeviceRequest(format!(
            "kernel `{}` was rejected by wgpu validation: {err}",
            request.address
        )));
    }

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("kernel_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(
            request.workgroups[0],
            request.workgroups[1],
            request.workgroups[2],
        );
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
    let output: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    read_buf.unmap();

    Ok(KernelDispatchOutput {
        output,
        bytes_allocated,
        workgroups: request.workgroups,
        adapter: adapter_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MUL_ADD_KERNEL: &str = r#"
        @group(0) @binding(0) var<storage, read> src: array<f32>;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @group(0) @binding(2) var<uniform> params: vec4<f32>;
        @compute @workgroup_size(4)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let i = gid.x;
            if (i < arrayLength(&src)) {
                dst[i] = src[i] * params.x + params.y;
            }
        }
    "#;

    fn request<'a>(
        address: &'a str,
        wgsl: &'a str,
        input: &'a [f32],
        params: [f32; 4],
        extension_limit_bytes: u64,
    ) -> KernelDispatchRequest<'a> {
        KernelDispatchRequest {
            address,
            wgsl,
            entry_point: "main",
            workgroups: [2, 1, 1],
            input,
            params,
            extension_limit_bytes,
        }
    }

    /// Gate: a known kernel changes a buffer exactly as predicted.
    ///
    /// `dst[i] = src[i] * params.x + params.y` on five inputs, dispatched as
    /// two workgroups of four threads (the fifth lane is masked by the shader).
    #[test]
    fn a_known_kernel_changes_a_buffer_as_predicted() {
        let input = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let req = request(
            "gpu_kernel:user.gate.k",
            MUL_ADD_KERNEL,
            &input,
            [2.0, 1.0, 0.0, 0.0],
            256 * 1024 * 1024,
        );
        let out = match dispatch_kernel(&req, &VramBudget::default()) {
            Ok(out) => out,
            // No adapter (a headless CI runner): the gate is a no-op there,
            // and the Dell host runs the device path.
            Err(GpuError::NoAdapter) => {
                eprintln!("skipped: no wgpu adapter on this host");
                return;
            }
            Err(e) => panic!("kernel dispatch failed: {e}"),
        };
        assert_eq!(out.output, vec![3.0, 5.0, 7.0, 9.0, 11.0]);
        assert_eq!(out.bytes_allocated, 12 * 5 + 16);
        assert_eq!(out.workgroups, [2, 1, 1]);
        assert!(!out.adapter.is_empty());
    }

    /// Gate: a request past the per-extension allowance refuses by name with
    /// the shortfall, before any adapter or buffer is touched.
    #[test]
    fn an_over_budget_kernel_is_refused_by_name_with_the_shortfall() {
        // 300 MiB of buffers under the 256 MiB default per-extension budget:
        // 12n + 16 = 314_572_816 bytes for 26_214_400 f32 elements.
        let bytes = kernel_dispatch_bytes(26_214_400).unwrap();
        assert_eq!(bytes, 314_572_816);
        let err =
            check_kernel_budget("gpu_kernel:user.gate.big", bytes, 256 * 1024 * 1024, &VramBudget::default())
                .unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("gpu_kernel:user.gate.big"),
            "refusal must name the kernel: {text}"
        );
        assert!(text.contains("per-extension limit"), "{text}");
        assert!(text.contains("shortfall"), "{text}");
        match err {
            GpuError::KernelBudgetExceeded(r) => {
                assert_eq!(r.bound, KernelBudgetBound::Extension);
                assert_eq!(r.requested_bytes, bytes);
                assert_eq!(r.limit_bytes, 256 * 1024 * 1024);
                assert_eq!(r.shortfall_bytes, bytes - 256 * 1024 * 1024);
                assert_eq!(r.governor_limit_bytes, 5_000 * 1024 * 1024);
            }
            other => panic!("expected KernelBudgetExceeded, got {other:?}"),
        }

        // The same refusal straight from `dispatch_kernel` on a small input
        // with a tiny allowance: it refuses before the adapter lookup, so
        // this passes on a host with no GPU too.
        let input = [1.0_f32; 10];
        let req = request(
            "gpu_kernel:user.gate.big",
            MUL_ADD_KERNEL,
            &input,
            [0.0; 4],
            64,
        );
        let err = dispatch_kernel(&req, &VramBudget::default()).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("gpu_kernel:user.gate.big"), "{text}");
        assert!(text.contains("shortfall"), "{text}");
        assert!(text.contains("nothing was allocated"), "{text}");
        assert!(matches!(err, GpuError::KernelBudgetExceeded(_)));
    }

    /// The governor ceiling binds when a manifest raises the extension
    /// allowance past the 5,000 MB hard limit (or the governor has less
    /// remaining than the extension asks for).
    #[test]
    fn the_governor_ceiling_binds_when_the_extension_allowance_is_higher() {
        let mut governor = VramBudget::default();
        // 5,000 MB hard limit less 5,000 MB already tracked = 0 bytes left.
        governor.track_allocation(5_000 * 1024 * 1024);
        let err = check_kernel_budget(
            "gpu_kernel:user.gate.huge",
            64,
            8 * 1024 * 1024 * 1024,
            &governor,
        )
        .unwrap_err();
        let text = err.to_string();
        assert!(text.contains("governor limit"), "{text}");
        assert!(text.contains("shortfall"), "{text}");
        match err {
            GpuError::KernelBudgetExceeded(r) => {
                assert_eq!(r.bound, KernelBudgetBound::Governor);
                assert_eq!(r.limit_bytes, 0);
                assert_eq!(r.shortfall_bytes, 64);
            }
            other => panic!("expected KernelBudgetExceeded, got {other:?}"),
        }
        // A tiny request inside both ceilings is admitted unchanged.
        let mut fresh = VramBudget::default();
        assert_eq!(check_kernel_budget("k", 64, 256 * 1024 * 1024, &fresh).unwrap(), 64);
        fresh.track_allocation(5_000 * 1024 * 1024 - 64);
        assert_eq!(
            check_kernel_budget("k", 64, 256 * 1024 * 1024, &fresh).unwrap(),
            64
        );
        assert!(check_kernel_budget("k", 65, 256 * 1024 * 1024, &fresh).is_err());
    }

    /// Invalid inputs are refused before the budget or the device: non-finite
    /// values are named by index, and malformed WGSL names the position.
    #[test]
    fn bad_inputs_are_refused_before_any_allocation() {
        let input = [1.0_f32, f32::NAN];
        let req = request(
            "gpu_kernel:user.gate.bad",
            MUL_ADD_KERNEL,
            &input,
            [0.0; 4],
            256 * 1024 * 1024,
        );
        let text = dispatch_kernel(&req, &VramBudget::default())
            .unwrap_err()
            .to_string();
        assert!(text.contains("input[1]"), "{text}");
        assert!(text.contains("finite"), "{text}");

        let ok = [1.0_f32];
        let req = request(
            "gpu_kernel:user.gate.bad",
            "not wgsl at all",
            &ok,
            [0.0; 4],
            256 * 1024 * 1024,
        );
        let text = dispatch_kernel(&req, &VramBudget::default())
            .unwrap_err()
            .to_string();
        assert!(text.contains("WGSL does not parse"), "{text}");

        // A valid module with no entry point of that name names the one asked
        // for and what is present.
        let req = KernelDispatchRequest {
            address: "gpu_kernel:user.gate.bad",
            wgsl: MUL_ADD_KERNEL,
            entry_point: "nope",
            workgroups: [1, 1, 1],
            input: &ok,
            params: [0.0; 4],
            extension_limit_bytes: 256 * 1024 * 1024,
        };
        let text = dispatch_kernel(&req, &VramBudget::default())
            .unwrap_err()
            .to_string();
        assert!(text.contains("no entry point named `nope`"), "{text}");
        assert!(text.contains("main"), "{text}");
    }

    #[test]
    fn the_buffer_byte_count_is_three_f32_buffers_plus_the_uniform() {
        assert_eq!(kernel_dispatch_bytes(1), Some(28));
        assert_eq!(kernel_dispatch_bytes(1000), Some(12_016));
        assert_eq!(kernel_dispatch_bytes(usize::MAX), None);
    }
}
