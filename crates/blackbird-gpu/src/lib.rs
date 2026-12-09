//! Headless `wgpu` GPU adapter probe and VRAM budget integration.
//! Phase 2 will add D3Q19 LBM WGSL compute kernels and chunked 256 MiB / 1 GiB buffers.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use blackbird_core::{AllocationPlan, GovernorError, VramBudget};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no suitable discrete/integrated GPU adapter found via wgpu")]
    NoAdapter,
    #[error(transparent)]
    Governor(#[from] GovernorError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterReport {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub max_buffer_size_bytes: u64,
    pub max_storage_buffer_binding_size_bytes: u64,
    pub max_compute_invocations_per_workgroup: u32,
    pub recommended_chunk_mib: u64,
}

fn block_on_ready<F: Future>(mut fut: F) -> F::Output {
    fn noop(_: *const ()) {}
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VTABLE)
    }
    const VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    // SAFETY: `fut` is pinned on the stack and never moved before `block_on_ready` returns.
    let mut pinned = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Probes the primary high-performance `wgpu` adapter and reports buffer limits.
pub fn probe_gpu() -> Result<GpuAdapterReport, GpuError> {
    let instance = wgpu::Instance::default();
    let adapter = block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|_| GpuError::NoAdapter)?;

    let info = adapter.get_info();
    let limits = adapter.limits();
    let recommended_chunk_mib = if limits.max_storage_buffer_binding_size >= 1024 * 1024 * 1024 {
        1024
    } else {
        (limits.max_storage_buffer_binding_size / (1024 * 1024)).min(256)
    };

    Ok(GpuAdapterReport {
        name: info.name,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: info.driver,
        driver_info: info.driver_info,
        max_buffer_size_bytes: limits.max_buffer_size,
        max_storage_buffer_binding_size_bytes: limits.max_storage_buffer_binding_size,
        max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
        recommended_chunk_mib,
    })
}

/// Validates a planned 3D LBM lattice against the 5.0 GB VRAM governor.
pub fn validate_lattice_budget(
    nx: u64,
    ny: u64,
    nz: u64,
    bytes_per_cell: u64,
) -> Result<AllocationPlan, GpuError> {
    let budget = VramBudget::default();
    Ok(budget.check_lattice(nx, ny, nz, bytes_per_cell)?)
}
