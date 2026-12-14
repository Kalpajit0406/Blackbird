//! GPU D3Q19 LBM driver (`blackbird-gpu::lbm`) with VRAM governor & MLUPS benchmark.

//! Uses single-buffer in-place Esoteric-Pull (Lehmann 2022, Computation 10(6):92)

//! with GPU-side initialization so 384^3 fits cleanly inside 5,000 MB on RTX 3050 6 GB.

/// Shortest interval the wall clock can be trusted to have resolved, seconds.
///
/// MLUPS is a throughput: cells x steps over measured wall time. An interval
/// below a microsecond is not a measurement of a GPU run (submission and
/// polling alone take milliseconds), and dividing by it would report a
/// throughput the run did not achieve. Flooring the *interval* here keeps the
/// number finite for the JSON receipt and makes it a conservative lower bound,
/// which is stated beside every place it is used.
const MIN_MEASURED_INTERVAL_S: f64 = 1.0e-6;




use std::time::{Duration, Instant};



use bytemuck::{Pod, Zeroable};

use wgpu::util::DeviceExt;



use crate::{GpuError, block_on_ready, probe_gpu, request_compute_device, validate_lattice_budget};

/// Byte size of a GPU buffer holding `n_elems` stored elements, padded up
/// to wgpu's 4-byte buffer/copy alignment (`COPY_BUFFER_ALIGNMENT`).
///
/// The FP16 `f_hi` buffer holds 9 elements per cell at 2 bytes each, so an
/// odd cell count (185^3, 63^3, 1^3, ...) gives 18*n bytes, 2 mod 4, and
/// wgpu validation rejects the buffer creation / binding / copy — the
/// cycle-10 odd-cell `lbm-bench` panic. Padding the tail by 2 bytes fixes
/// every odd lattice without rounding the user's dims: the shader indexes
/// by `q * n_cells + idx` from the params, never `arrayLength`, so the pad
/// element is never read or written, and the reported lattice dims stay
/// exactly the dims requested. FP32 buffers (4-byte elements) and `f_lo`
/// (20*n bytes in FP16) are already multiples of 4 and get no padding.
fn aligned_buffer_bytes(n_elems: u64, elem_bytes: u64) -> u64 {
    (n_elems * elem_bytes).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
}

/// Wall-time budget for one submitted chunk of GPU LBM steps.
///
/// Steps are encoded, submitted, and awaited in chunks sized to run
/// about this long, with the cancel token polled between chunks, so
/// cancel latency is bounded by roughly one chunk on any device. A
/// fixed step count cannot do that: one 96^3 step measures ~0.4-0.6 s
/// on llvmpipe (software Vulkan, shared VM CPU, release) but is
/// sub-millisecond at the RTX 3050 MLUPS targets, so a chunk that is
/// responsive on the software renderer would sync thousands of times
/// per second on the real card and understate the MLUPS the bench
/// exists to measure, while a chunk sized for the card would leave a
/// software-renderer cancel waiting minutes (the cycle-3 sweep FAIL:
/// all 200,000 steps in one submission). 100 ms keeps the sync cost
/// (one submit + poll wait + re-encode per chunk) a negligible
/// fraction of chunk time on a real GPU while bounding the wait
/// after a cancel to about a tenth of a second plus at most one
/// step, which no chunking can preempt.
pub(crate) const GPU_CHUNK_TARGET: Duration = Duration::from_millis(100);

/// Largest chunk the planner will grow to, however fast steps run.
/// Bounds encoder size (one compute pass per step) and the work a
/// single submission can hold if step cost suddenly drops.
const GPU_CHUNK_MAX_STEPS: u32 = 4096;

/// Adaptive chunk sizing for submitted GPU step ranges: start at one
/// step (the first chunk is bounded by a single step's cost on an
/// unknown device), then scale toward [`GPU_CHUNK_TARGET`] from the
/// measured chunk wall time. Growth is capped at 4x per chunk so a
/// noisy fast measurement (or a first chunk that ran before the
/// device warmed up) cannot jump straight to an unbounded
/// submission; shrinkage is uncapped so a slow chunk immediately
/// returns to a bounded size.
pub(crate) struct GpuChunkPlanner {
    next_steps: u32,
}

impl GpuChunkPlanner {
    pub(crate) fn new() -> Self {
        Self { next_steps: 1 }
    }

    /// Steps to submit next, never more than `remaining`.
    pub(crate) fn take(&self, remaining: u32) -> u32 {
        self.next_steps.min(remaining)
    }

    /// Record a finished chunk's wall time (encode + submit + wait)
    /// and size the next chunk toward the target.
    pub(crate) fn observe(&mut self, chunk_steps: u32, elapsed: Duration) {
        if elapsed.is_zero() {
            // Below clock resolution: treat as very fast, grow at the cap.
            self.next_steps = chunk_steps
                .saturating_mul(4)
                .clamp(1, GPU_CHUNK_MAX_STEPS);
            return;
        }
        let scaled = (chunk_steps as f64 * GPU_CHUNK_TARGET.as_secs_f64()
            / elapsed.as_secs_f64())
        .round();
        let growth_cap = chunk_steps.saturating_mul(4).max(1) as f64;
        self.next_steps = scaled.clamp(1.0, growth_cap.min(GPU_CHUNK_MAX_STEPS as f64)) as u32;
    }
}

/// Run steps `range` of a two-bind-group (even/odd parity) GPU LBM
/// kernel in bounded submitted chunks, polling `cancel` before each
/// chunk and while encoding it. Each chunk is awaited before the
/// next is encoded, so a cancel that lands mid-chunk waits at most
/// for that chunk (about [`GPU_CHUNK_TARGET`], or one step if a
/// single step is slower) and no further work is submitted. The
/// dispatch sequence is identical to one unchunked submission —
/// same steps, same parity order — so results differ only in wall
/// time. `what`/`total_steps` name the run in the cancellation
/// message, whose step count is the global index reached.
pub(crate) struct GpuStepRunner<'a> {
    pub(crate) device: &'a wgpu::Device,
    pub(crate) queue: &'a wgpu::Queue,
    pub(crate) pipe: &'a wgpu::ComputePipeline,
    pub(crate) bg_even: &'a wgpu::BindGroup,
    pub(crate) bg_odd: &'a wgpu::BindGroup,
    pub(crate) wg_x: u32,
    pub(crate) wg_y: u32,
}

impl GpuStepRunner<'_> {
    pub(crate) fn run_chunked(
        &self,
        range: std::ops::Range<u32>,
        total_steps: u32,
        what: &str,
        cancel: &blackbird_core::CancelToken,
        planner: &mut GpuChunkPlanner,
    ) -> Result<(), GpuError> {
        let (device, queue, pipe) = (self.device, self.queue, self.pipe);
        let (bg_even, bg_odd, wg_x, wg_y) = (self.bg_even, self.bg_odd, self.wg_x, self.wg_y);
        let mut step = range.start;
        while step < range.end {
            if cancel.is_cancelled() {
                return Err(GpuError::Cancelled(format!(
                    "{what} cancelled after step {step} of {total_steps}; submitted chunks finished on the device and no further work was submitted"
                )));
            }
            let chunk = planner.take(range.end - step);
            let chunk_start = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for s in step..step + chunk {
                if cancel.is_cancelled() {
                    // Dropping the encoder discards the unsubmitted chunk.
                    return Err(GpuError::Cancelled(format!(
                        "{what} cancelled after step {step} of {total_steps}; submitted chunks finished on the device and no further work was submitted"
                    )));
                }
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, if s % 2 == 0 { bg_even } else { bg_odd }, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            planner.observe(chunk, chunk_start.elapsed());
            step += chunk;
        }
        Ok(())
    }
}



#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct LbmParams {

    nx: u32,

    ny: u32,

    nz: u32,

    step_parity: u32,

    omega: f32,

    body_fx: f32,

    u_lid: f32,

    omega_minus: f32,

    collision_mode: u32,

    init_mode: u32,

    u_inlet: f32,

    rho_outlet: f32,

    cs_smag: f32,

    // Job 5 coupling: local force (Guo form per axis) applied only at

    // cell `couple_idx` when `couple_on` is 1. Zero keeps the hot path.

    couple_on: u32,

    couple_idx: u32,

    couple_fx: f32,

    couple_fy: f32,

    couple_fz: f32

    ,

}



/// Job 3 case settings for the general D3Q19 GPU runner. `flags` uses
/// 0=fluid, 1=solid, 2=moving lid, 5=velocity inlet, 6=pressure outlet.
/// `body_fx` is a Guo volume force; `cs_smag` 0 disables LES.
#[derive(Debug, Clone)]
pub struct LbmCase {

    pub nx: u32,

    pub ny: u32,

    pub nz: u32,

    pub steps: u32,

    pub omega: f64,

    pub body_fx: f64,

    pub u_lid: f64,

    pub u_inlet: f64,

    pub rho_outlet: f64,

    pub cs_smag: f64,

    pub collision: LbmCollision,

    pub force_fp32: bool,

    /// Half-way through the run, swap body force to this value (on-the-fly).
    pub body_fx_second_half: Option<f64>,

    pub flags: Vec<u32>,

}



impl LbmCase {

    pub fn new(nx: u32, ny: u32, nz: u32, steps: u32, flags: Vec<u32>) -> Self {

        Self {

            nx,

            ny,

            nz,

            steps,

            omega: 1.0,

            body_fx: 0.0,

            u_lid: 0.0,

            u_inlet: 0.0,

            rho_outlet: 1.0,

            cs_smag: 0.0,

            collision: LbmCollision::Srt,

            force_fp32: false,

            body_fx_second_half: None,

            flags,

        }

    }



    /// Channel flags: y=0 and y=ny-1 solid walls (half-way bounce-back).
    pub fn channel_flags(nx: u32, ny: u32, nz: u32) -> Vec<u32> {

        let mut flags = vec![0u32; (nx * ny * nz) as usize];

        for z in 0..nz {

            for x in 0..nx {

                flags[(z * nx * ny + x) as usize] = 1;

                flags[(z * nx * ny + (ny - 1) * nx + x) as usize] = 1;

            }

        }

        flags

    }

}



#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LbmFieldResult {

    pub adapter_name: String,

    pub use_f16: bool,

    pub fp16_scheme: String,

    pub collision: String,

    pub steps: u32,

    pub elapsed_ms: f64,

    pub mlups: f64,

    pub mean_rho: f64,

    pub total_mass: f64,

    pub mean_ux: f64,

    pub mean_abs_uy: f64,

    /// `ux` averaged over all x,z at each y (length ny).
    pub ux_by_y: Vec<f64>,

    /// `rho` averaged over all x,z at each y (length ny).
    pub rho_by_y: Vec<f64>,

    /// max |u| over fluid cells.
    pub max_speed: f64,

    /// RMS velocity fluctuation around the y-mean ux profile (LES on/off probe).
    pub rms_fluct: f64,

    /// L2 norm of the readback f array (field-level comparison).
    pub f_l2: f64,

    /// Cells whose density came back below `blackbird_core::lattice::MIN_LATTICE_RHO`.
    ///
    /// Such a cell is collapsed: its populations no longer describe a gas. It is
    /// left at rest and counted here. The readback used to divide by
    /// `rho.max(1e-6)`, so a `1e-20` cell was amplified into a velocity of order
    /// `1e14` and `max_speed` reported that number as if it were a measurement —
    /// the same fabricated magnitude the CPU solver already refuses.
    #[serde(default)]
    pub collapsed_cells: usize,

}



#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LbmGpuBenchResult {

    pub adapter_name: String,

    pub nx: u32,

    pub ny: u32,

    pub nz: u32,

    pub steps: u32,

    pub use_f16: bool,

    pub collision: String,

    pub omega_plus: f32,

    pub omega_minus: f32,

    pub fp16_scheme: String,

    pub elapsed_ms: f64,

    pub mlups: f64,

    /// Allocated size of the `f_hi` storage buffer in bytes, including
    /// alignment padding. The lattice dims above are the dims requested;
    /// padding never changes them.
    #[serde(default)]
    pub f_hi_buffer_bytes: u64,

    /// Alignment padding added to `f_hi_buffer_bytes` (2 for an odd cell
    /// count in FP16, 0 otherwise), so a padded allocation is visible in
    /// the output instead of silent.
    #[serde(default)]
    pub buffer_padding_bytes: u64,

}



/// Collision operator for the D3Q19 bench kernel (clean-room, Job 2).
/// `Srt` is the classic single-relaxation BGK form. `Trt` relaxes the
/// symmetric (even) part of each opposite pair with `omega_plus` and the
/// antisymmetric (odd) part with `omega_minus`, following Ginzburg et al.'s
/// two-relaxation-time formulation as summarised in public LBM_saclay /
/// waLBerla documentation: f+ = (f_i + f_opp)/2, f- = (f_i - f_opp)/2,
/// collide each part toward its equilibrium part at its own rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbmCollision {

    Srt,

    Trt,

}



impl LbmCollision {

    pub fn as_str(self) -> &'static str {

        match self {

            LbmCollision::Srt => "srt",

            LbmCollision::Trt => "trt",

        }

    }

    fn mode_flag(self) -> u32 {

        match self {

            LbmCollision::Srt => 0,

            LbmCollision::Trt => 1,

        }

    }

}



/// Magic parameter Lambda = (1/omega_plus - 1/2) * (1/omega_minus - 1/2).
/// Lambda = 3/16 puts the effective bounce-back wall halfway between
/// fluid and solid nodes for straight walls (public TRT literature).
pub const TRT_MAGIC_LAMBDA: f64 = 3.0 / 16.0;



/// Derive the TRT antisymmetric rate from the viscosity-linked symmetric
/// rate so the magic parameter holds. Returns Err when no positive
/// `omega_minus < 2` can satisfy it (omega_plus >= 2, or tau+ <= 1/2).
pub fn trt_omega_minus(omega_plus: f64) -> Result<f64, String> {

    if !(omega_plus > 0.0 && omega_plus < 2.0) {

        return Err(format!("omega_plus {omega_plus} outside (0, 2)"));

    }

    let tau_plus_minus_half = 1.0 / omega_plus - 0.5;

    if tau_plus_minus_half <= 0.0 {

        return Err(format!("omega_plus {omega_plus} gives tau+ <= 1/2"));

    }

    let tau_minus = TRT_MAGIC_LAMBDA / tau_plus_minus_half + 0.5;

    let omega_minus = 1.0 / tau_minus;

    if !(omega_minus > 0.0 && omega_minus < 2.0) {

        return Err(format!("derived omega_minus {omega_minus} outside (0, 2)"));

    }

    Ok(omega_minus)

}



/// Reference TRT pair collision in plain Rust (mirrors the WGSL formula).
/// Used by unit tests; the GPU path implements the same equations in WGSL.
/// With `omega_minus == omega_plus` this reduces exactly to SRT/BGK.
#[allow(dead_code)]
pub fn trt_collide_pair(

    f_pos: f64,

    f_neg: f64,

    feq_pos: f64,

    feq_neg: f64,

    omega_plus: f64,

    omega_minus: f64,

) -> (f64, f64) {

    let f_sym = 0.5 * (f_pos + f_neg);

    let f_anti = 0.5 * (f_pos - f_neg);

    let e_sym = 0.5 * (feq_pos + feq_neg);

    let e_anti = 0.5 * (feq_pos - feq_neg);

    let d_sym = omega_plus * (f_sym - e_sym);

    let d_anti = omega_minus * (f_anti - e_anti);

    (f_pos - d_sym - d_anti, f_neg - d_sym + d_anti)

}



/// Raw D3Q19 state read back from the GPU storage buffers (Job 8
/// checkpoint). `lo`/`hi` hold the *stored* elements exactly as they sit
/// in the buffers: decoded f32 moments (FP32 mode) or the raw FP16
/// bit patterns' values (FP16 mode, one f32 per stored element holding
/// the exact FP16 value, so no information is lost on the round trip).
/// Layout matches `run_lbm_case` storage: lo = q 0..9 by cell, hi = q
/// 10..18 by cell. `steps_done` fixes the Esoteric-Pull step parity, so
/// a restart can continue the same step sequence.
#[derive(Debug, Clone)]
pub struct LbmCheckpoint {

    pub nx: u32,

    pub ny: u32,

    pub nz: u32,

    pub steps_done: u32,

    pub use_f16: bool,

    pub lo: Vec<f32>,

    pub hi: Vec<f32>,

}



impl LbmCheckpoint {

    /// FNV-1a 64-bit hash over the raw stored bytes (lo then hi), so a
    /// restart-equals-continuous-run gate can compare states exactly.
    pub fn state_hash(&self) -> u64 {

        fnv1a_bytes(&self.lo)

            .wrapping_mul(0x100000001b3)

            .wrapping_add(fnv1a_bytes(&self.hi))

    }



    /// Number of stored elements (19 per cell when lo/hi are complete).
    pub fn stored_len(&self) -> usize {

        self.lo.len() + self.hi.len()

    }

}



fn fnv1a_bytes(v: &[f32]) -> u64 {

    let mut h: u64 = 0xcbf29ce484222325;

    for x in v {

        for b in x.to_le_bytes() {

            h ^= b as u64;

            h = h.wrapping_mul(0x100000001b3);

        }

    }

    h

}



/// Decode one stored element to its f32 value (FP16: exact value of the
/// stored FP16 bit pattern; FP32: the value itself).
/// Decode `count` consecutive stored elements from a read-back buffer into f32 values.
fn decode_all(bytes: &[u8], count: usize, elem_bytes: u64, use_f16: bool) -> Vec<f32> {
    (0..count)
        .map(|i| decode_stored(bytes, i * elem_bytes as usize, use_f16))
        .collect()
}

fn decode_stored(bytes: &[u8], off: usize, use_f16: bool) -> f32 {

    if use_f16 {

        f16_to_f32_bits(u16::from_le_bytes([bytes[off], bytes[off + 1]]))

    } else {

        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])

    }

}



/// Encode one decoded f value into its raw stored element (FP16: stores
/// f - w_q as IEEE FP16, the same shift the shader applies; FP32: identity).
fn encode_stored(f: f32, w_q: f32, use_f16: bool) -> f32 {

    if use_f16 {

        f16_to_f32_bits(f32_to_f16_bits(f - w_q))

    } else {

        f

    }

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

    run_lbm_gpu_bench_opts(nx, ny, nz, steps, force_fp32, LbmCollision::Srt)

}



/// Full bench entry point: storage mode plus collision operator.
/// The FP16 path stores DDFs as IEEE FP16 shifted by the rest-equilibrium
/// weight of each direction (`f - w_q`, decode adds `w_q` back), so the
/// stored deviations sit near zero where FP16 spacing is finer. This is
/// the FP16S-style range-shifted hardware-convert scheme in public
/// FluidX3D/LBM literature, implemented clean-room here; arithmetic stays
/// FP32. `fp16_scheme` in the result names what actually ran.
pub fn run_lbm_gpu_bench_opts(

    nx: u32,

    ny: u32,

    nz: u32,

    steps: u32,

    force_fp32: bool,

    collision: LbmCollision,

) -> Result<LbmGpuBenchResult, GpuError> {

    run_lbm_gpu_bench_impl(nx, ny, nz, steps, force_fp32, collision, &blackbird_core::CancelToken::never())

}

/// [`run_lbm_gpu_bench`] with cooperative cancellation. Steps are
/// submitted in bounded chunks (see [`GpuChunkPlanner`]: ~100 ms of
/// work per submission, awaited before the next chunk is encoded),
/// with the token polled between chunks, so cancel latency is
/// bounded by about one chunk on any device instead of by the whole
/// bench. The dispatch sequence is unchanged, so a completed bench
/// reports the same step count and MLUPS formula; the only cost is
/// one submit + poll wait per ~100 ms of steps.
pub fn run_lbm_gpu_bench_cancellable(
    nx: u32,
    ny: u32,
    nz: u32,
    steps: u32,
    cancel: &blackbird_core::CancelToken,
) -> Result<LbmGpuBenchResult, GpuError> {
    run_lbm_gpu_bench_impl(nx, ny, nz, steps, false, LbmCollision::Srt, cancel)
}

fn run_lbm_gpu_bench_impl(

    nx: u32,

    ny: u32,

    nz: u32,

    steps: u32,

    force_fp32: bool,

    collision: LbmCollision,

    cancel: &blackbird_core::CancelToken,

) -> Result<LbmGpuBenchResult, GpuError> {

    let omega_plus: f64 = 1.2;

    let omega_minus: f64 = match collision {

        LbmCollision::Srt => omega_plus,

        LbmCollision::Trt => trt_omega_minus(omega_plus)

            .map_err(|e| GpuError::DeviceRequest(format!("TRT setup: {e}")))?,

    };

    let report = probe_gpu()?;

    let use_f16 = report.supports_f16 && !force_fp32;

    // Single-buffer Esoteric-Pull: 55 B/cell in FP16, 96 B/cell in FP32

    let bytes_per_cell = if use_f16 { 55 } else { 96 };

    let fp16_scheme = if use_f16 {

        "fp16_shifted_by_weight"

    } else if force_fp32 {

        "fp32_forced"

    } else {

        "fp32_no_sh16"

    };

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

        size: aligned_buffer_bytes(10 * n_cells, elem_bytes),

        usage: wgpu::BufferUsages::STORAGE,

        mapped_at_creation: false,

    });

    // Odd cell counts pad this buffer by 2 bytes in FP16 (see
    // `aligned_buffer_bytes`); the lattice itself is not rounded.
    let f_hi_buffer_bytes = aligned_buffer_bytes(9 * n_cells, elem_bytes);
    let buffer_padding_bytes = f_hi_buffer_bytes - 9 * n_cells * elem_bytes;

    let buf_hi = device.create_buffer(&wgpu::BufferDescriptor {

        label: Some("lbm_f_hi"),

        size: f_hi_buffer_bytes,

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

            omega: omega_plus as f32,

            body_fx: 0.0,

            u_lid: 0.05,

            omega_minus: omega_minus as f32,

            collision_mode: collision.mode_flag(),

            init_mode: 0,

            u_inlet: 0.0,

            rho_outlet: 1.0,

            cs_smag: 0.0,

            couple_on: 0,

            couple_idx: 0,

            couple_fx: 0.0,

            couple_fy: 0.0,

            couple_fz: 0.0,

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

            omega: omega_plus as f32,

            body_fx: 0.0,

            u_lid: 0.05,

            omega_minus: omega_minus as f32,

            collision_mode: collision.mode_flag(),

            init_mode: 0,

            u_inlet: 0.0,

            rho_outlet: 1.0,

            cs_smag: 0.0,

            couple_on: 0,

            couple_idx: 0,

            couple_fx: 0.0,

            couple_fy: 0.0,

            couple_fz: 0.0,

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

    let runner = GpuStepRunner {
        device: &device,
        queue: &queue,
        pipe: &step_pipe,
        bg_even: &bg_even,
        bg_odd: &bg_odd,
        wg_x,
        wg_y,
    };
    let mut planner = GpuChunkPlanner::new();
    runner.run_chunked(0..steps, steps, "GPU LBM bench", cancel, &mut planner)?;

    if cancel.is_cancelled() {
        return Err(GpuError::Cancelled(format!(
            "GPU LBM bench cancelled after step {steps} of {steps}; submitted chunks finished on the device and its throughput is discarded"
        )));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mlups = ((n_cells as f64) * (steps as f64) / 1e6)
        / (elapsed_ms / 1000.0).max(MIN_MEASURED_INTERVAL_S);



    Ok(LbmGpuBenchResult {

        adapter_name: report.name,

        nx,

        ny,

        nz,

        steps,

        use_f16,

        collision: collision.as_str().to_string(),

        omega_plus: omega_plus as f32,

        omega_minus: omega_minus as f32,

        fp16_scheme: fp16_scheme.to_string(),

        elapsed_ms,

        mlups,

        f_hi_buffer_bytes,

        buffer_padding_bytes,

    })

}



fn make_params(

    case: &LbmCase,

    omega_minus: f64,

    step_parity: u32,

    body_fx: f64,

) -> LbmParams {

    LbmParams {

        nx: case.nx,

        ny: case.ny,

        nz: case.nz,

        step_parity,

        omega: case.omega as f32,

        body_fx: body_fx as f32,

        u_lid: case.u_lid as f32,

        omega_minus: omega_minus as f32,

        collision_mode: case.collision.mode_flag(),

        init_mode: 1,

        u_inlet: case.u_inlet as f32,

        rho_outlet: case.rho_outlet as f32,

        cs_smag: case.cs_smag as f32,

        couple_on: 0,

            couple_idx: 0,

        couple_fx: 0.0,

        couple_fy: 0.0,

        couple_fz: 0.0,

    }

}



/// The TRT antisymmetric rate this case must run at, or the reason it cannot.
///
/// `trt_omega_minus(...).unwrap_or(case.omega)` used to replace a failed
/// derivation with the symmetric rate, so a TRT case with an out-of-band
/// `omega` ran as SRT while still reporting `collision: "trt"`. The
/// antisymmetric rate is what carries the magic parameter
/// `Lambda = tau+ * (tau- - 1/2)`; dropping it changes the scheme, so it is
/// refused here instead.
pub(crate) fn trt_omega_minus_for_case(case: &LbmCase) -> Result<f64, GpuError> {
    match case.collision {
        LbmCollision::Srt => Ok(case.omega),
        LbmCollision::Trt => trt_omega_minus(case.omega).map_err(|e| {
            GpuError::BadInput {
                field: "omega",
                message: format!(
                    "TRT collision cannot derive its antisymmetric rate: {e}; the run \
                     would drop the TRT magic-parameter invariant and behave as SRT. \
                     Use a relaxation rate in (0, 2) or select the SRT collision"
                ),
            }
        }),
    }
}

/// Params variant for the blocked coupling runner: same layout, with the
/// local particle force switched on at one cell.
///
/// `omega_minus` is passed in already resolved (see
/// [`trt_omega_minus_for_case`]) so a failed derivation cannot be papered over
/// inside the parameter builder.
pub(crate) fn make_params_for_coupled(

    case: &LbmCase,

    omega_minus: f64,

    step_parity: u32,

    cell_idx: u32,

    force: [f32; 3],

    on: u32,

) -> LbmParams {

    let mut p = make_params(case, omega_minus, step_parity, case.body_fx);

    p.couple_on = on;

    p.couple_idx = cell_idx;

    p.couple_fx = force[0];

    p.couple_fy = force[1];

    p.couple_fz = force[2];

    p

}



#[allow(dead_code)]
fn make_params_coupled(

    case: &LbmCase,

    omega_minus: f64,

    step_parity: u32,

    cell_idx: u32,

    force: [f32; 3],

) -> LbmParams {

    let mut p = make_params(case, omega_minus, step_parity, case.body_fx);

    p.couple_on = 1;

    p.couple_idx = cell_idx;

    p.couple_fx = force[0];

    p.couple_fy = force[1];

    p.couple_fz = force[2];

    p

}



const CX19: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];

const CY19: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];

const CZ19: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];



/// Run `case`, then capture the raw stored state as an `LbmCheckpoint`
/// (Job 8). The checkpoint carries the exact stored elements and the
/// step count, so `run_lbm_case_from_checkpoint` can continue the run.
/// It is the single implementation of a GPU case run; `run_lbm_case`
/// reuses it and drops the state.
pub fn run_lbm_case_checkpointed(
    case: &LbmCase,
) -> Result<(LbmFieldResult, Vec<f32>, LbmCheckpoint), GpuError> {
    run_checkpointed_inner(case, &blackbird_core::CancelToken::never())
}

/// [`run_lbm_case_checkpointed`] with cooperative cancellation: the
/// step range runs in bounded submitted chunks (see
/// [`GpuChunkPlanner`]), the token is polled between chunks, and a
/// cancelled run returns [`GpuError::Cancelled`] naming the step
/// reached — no field result or checkpoint for a partial run.
pub fn run_lbm_case_checkpointed_cancellable(
    case: &LbmCase,
    cancel: &blackbird_core::CancelToken,
) -> Result<(LbmFieldResult, Vec<f32>, LbmCheckpoint), GpuError> {
    run_checkpointed_inner(case, cancel)
}

/// Continue a run from a checkpoint (Job 8). `case` supplies physics and
/// flags; the checkpoint supplies dims, raw state, and steps done, so the
/// next step parity matches a continuous run. Returns the field result
/// for the *additional* steps plus the new raw state.
pub fn run_lbm_case_from_checkpoint(
    case: &LbmCase,
    ckpt: &LbmCheckpoint,
) -> Result<(LbmFieldResult, Vec<f32>, LbmCheckpoint), GpuError> {
    run_lbm_case_from_checkpoint_cancellable(
        case,
        ckpt,
        &blackbird_core::CancelToken::never(),
    )
}

/// [`run_lbm_case_from_checkpoint`] with cooperative cancellation,
/// chunked and polled exactly like
/// [`run_lbm_case_checkpointed_cancellable`]. The step named in a
/// cancellation is the step within this continuation leg, not the
/// checkpoint's cumulative count.
pub fn run_lbm_case_from_checkpoint_cancellable(
    case: &LbmCase,
    ckpt: &LbmCheckpoint,
    cancel: &blackbird_core::CancelToken,
) -> Result<(LbmFieldResult, Vec<f32>, LbmCheckpoint), GpuError> {
    if ckpt.nx != case.nx || ckpt.ny != case.ny || ckpt.nz != case.nz {
        return Err(GpuError::DeviceRequest(format!(
            "checkpoint dims {}x{}x{} != case {}x{}x{}",
            ckpt.nx, ckpt.ny, ckpt.nz, case.nx, case.ny, case.nz
        )));
    }
    let n_cells = ((case.nx as u64) * (case.ny as u64) * (case.nz as u64)) as usize;
    let nc = n_cells;
    if ckpt.lo.len() != 10 * nc || ckpt.hi.len() != 9 * nc {
        return Err(GpuError::DeviceRequest(format!(
            "checkpoint state len {}+{} != 19 cells {nc}",
            ckpt.lo.len(),
            ckpt.hi.len()
        )));
    }
    let omega_minus: f64 = match case.collision {
        LbmCollision::Srt => case.omega,
        LbmCollision::Trt => trt_omega_minus(case.omega)
            .map_err(|e| GpuError::DeviceRequest(format!("TRT setup: {e}")))?,
    };
    let report = probe_gpu()?;
    let use_f16 = report.supports_f16 && !case.force_fp32;
    let bytes_per_cell: u64 = if use_f16 { 55 } else { 96 };
    let _plan = validate_lattice_budget(case.nx as u64, case.ny as u64, case.nz as u64, bytes_per_cell)?;
    let fp16_scheme = if use_f16 {
        "fp16_shifted_by_weight"
    } else if case.force_fp32 {
        "fp32_forced"
    } else {
        "fp32_no_sh16"
    };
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
    let elem_bytes: u64 = if use_f16 { 2 } else { 4 };
    let w19: [f32; 19] = [
        1.0 / 3.0,
        1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    ];
    let encode_all = |vals: &[f32], q0: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * elem_bytes as usize);
        for (i, &v) in vals.iter().enumerate() {
            let q = q0 + i / nc;
            if use_f16 {
                let decoded = v;
                let stored = encode_stored(decoded + w19[q], w19[q], use_f16);
                out.extend_from_slice(&u16::to_le_bytes(f32_to_f16_bits(stored)));
            } else {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Same 4-byte alignment as the fresh-run buffers: an odd cell
        // count makes the FP16 `hi` upload 2 mod 4 bytes. The pad element
        // is never indexed by the shader.
        out.resize(
            aligned_buffer_bytes(vals.len() as u64, elem_bytes) as usize,
            0,
        );
        out
    };
    let mk = |label: &'static str, bytes: Vec<u8>| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let buf_lo = mk("lbm_ckpt_lo", encode_all(&ckpt.lo, 0));
    let buf_hi = mk("lbm_ckpt_hi", encode_all(&ckpt.hi, 10));
    let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lbm_ckpt_flags_r"),
        contents: bytemuck::cast_slice(&case.flags),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let t0 = Instant::now();
    session_run(&device, &queue, case, omega_minus, &buf_lo, &buf_hi, &flag_buf, ckpt.steps_done, case.steps, use_f16, false, cancel)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let lo_bytes = readback_bytes(&queue, &device, &buf_lo, 10 * nc, elem_bytes);
    let hi_bytes = readback_bytes(&queue, &device, &buf_hi, 9 * nc, elem_bytes);
    let lo = decode_all(&lo_bytes, 10 * nc, elem_bytes, use_f16);
    let hi = decode_all(&hi_bytes, 9 * nc, elem_bytes, use_f16);
    let next = LbmCheckpoint {
        nx: case.nx,
        ny: case.ny,
        nz: case.nz,
        steps_done: ckpt.steps_done + case.steps,
        use_f16,
        lo,
        hi,
    };
    let (mut result, f) = finish_case(case, &report, use_f16, fp16_scheme, &lo_bytes, &hi_bytes, nc, elem_bytes, ckpt.steps_done + case.steps);
    result.elapsed_ms = elapsed_ms;
    result.mlups =
        ((nc as f64) * (case.steps as f64) / 1e6) / (elapsed_ms / 1000.0).max(MIN_MEASURED_INTERVAL_S);
    Ok((result, f, next))
}

/// Run a general Job 3 case (host flags, volume force, LES, inlet/outlet)
/// on the GPU and read the cell-average field back to host. Readback uses
/// moments (rho, u) gathered per cell; the raw f L2 norm is included for
/// FP16-vs-FP32 comparison. Streaming parity handling: after an even
/// number of steps the local f sets are the stored sets; after an odd
/// number each opposite pair is swapped, which the host undoes here.
/// Run init + steps on an existing device session (Job 8 plumbing).
/// `steps_done` shifts the step parity so a restored run continues the
/// same sequence as a continuous run. `run_init` is false for a restore
/// (host-uploaded state must not be overwritten).
///
/// The step ranges (both body-force halves) run through
/// [`GpuStepRunner::run_chunked`] with one shared [`GpuChunkPlanner`]:
/// this loop used to encode each half as a single submission, so a
/// cancel could wait for half the run. Chunking keeps the dispatch
/// sequence — same steps, same parity order, same half split —
/// identical, so results change only in wall time. The init dispatch
/// is a single pass and stays one submission; a token already fired
/// before it is honoured before any step is submitted.
#[allow(clippy::too_many_arguments)]
fn session_run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    case: &LbmCase,
    omega_minus: f64,
    buf_lo: &wgpu::Buffer,
    buf_hi: &wgpu::Buffer,
    flag_buf: &wgpu::Buffer,
    steps_done: u32,
    n_steps: u32,
    use_f16: bool,
    run_init: bool,
    cancel: &blackbird_core::CancelToken,
) -> Result<(), GpuError> {
    let shader_src = if use_f16 {
        include_str!("lbm_d3q19_f16.wgsl")
    } else {
        include_str!("lbm_d3q19.wgsl")
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lbm_session"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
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
    let mk_uni = |parity: u32, body_fx: f64, init_mode: u32| {
        let mut prm = make_params(case, omega_minus, parity, body_fx);
        prm.init_mode = init_mode;
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_session_params"),
            contents: bytemuck::bytes_of(&prm),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    };
    let init_mode = if run_init { 1u32 } else { 2u32 };
    let uni = [mk_uni(0, case.body_fx, init_mode), mk_uni(1, case.body_fx, init_mode)];
    let uni2 = case.body_fx_second_half.map(|bf| [mk_uni(0, bf, init_mode), mk_uni(1, bf, init_mode)]);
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
    let bg = [mk_bg(&uni[0]), mk_bg(&uni[1])];
    let bg2 = uni2.as_ref().map(|u| [mk_bg(&u[0]), mk_bg(&u[1])]);
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let init_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lbm_session_init"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("init_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let step_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lbm_session_step"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let n_cells = (case.nx as u64) * (case.ny as u64) * (case.nz as u64);
    let wg_size: u32 = if use_f16 { 128 } else { 64 };
    let total_wg = (n_cells as u32).div_ceil(wg_size);
    let wg_x = total_wg.min(65_535);
    let wg_y = total_wg.div_ceil(wg_x);
    if run_init {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&init_pipe);
            pass.set_bind_group(0, &bg[0], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }
    let halfway = n_steps / 2;
    let first = if case.body_fx_second_half.is_some() { halfway } else { n_steps };
    // The runner picks `bg_even` for even local steps; the session's
    // parity is `(steps_done + s) % 2`, so an odd `steps_done` swaps
    // which bind group is "even" for this leg.
    let parity0 = (steps_done % 2) as usize;
    let mut planner = GpuChunkPlanner::new();
    GpuStepRunner {
        device,
        queue,
        pipe: &step_pipe,
        bg_even: &bg[parity0],
        bg_odd: &bg[1 - parity0],
        wg_x,
        wg_y,
    }
    .run_chunked(0..first, n_steps, "GPU LBM case", cancel, &mut planner)?;
    if case.body_fx_second_half.is_some() {
        let bg2r = bg2.as_ref().expect("second-half params");
        GpuStepRunner {
            device,
            queue,
            pipe: &step_pipe,
            bg_even: &bg2r[parity0],
            bg_odd: &bg2r[1 - parity0],
            wg_x,
            wg_y,
        }
        .run_chunked(
            halfway..n_steps,
            n_steps,
            "GPU LBM case (second half, swapped body force)",
            cancel,
            &mut planner,
        )?;
    }
    Ok(())
}

fn readback_bytes(
    queue: &wgpu::Queue,
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    n_elems: usize,
    elem_bytes: u64,
) -> Vec<u8> {
    // Copy size and staging buffer must be 4-aligned like the source
    // buffer; the pad tail is truncated off the returned bytes so callers
    // see exactly `n_elems` stored elements.
    let copy_bytes = aligned_buffer_bytes(n_elems as u64, elem_bytes);
    let stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lbm_readback"),
        size: copy_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    e.copy_buffer_to_buffer(buf, 0, &stage, 0, copy_bytes);
    queue.submit([e.finish()]);
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let slice = stage.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    rx.recv().expect("map callback").expect("map read");
    let mut bytes = slice.get_mapped_range().expect("mapped range").to_vec();
    bytes.truncate(n_elems * elem_bytes as usize);
    bytes
}

#[allow(clippy::too_many_arguments)]
fn finish_case(
    case: &LbmCase,
    report: &crate::GpuAdapterReport,
    use_f16: bool,
    fp16_scheme: &str,
    lo_bytes: &[u8],
    hi_bytes: &[u8],
    nc: usize,
    elem_bytes: u64,
    total_steps: u32,
) -> (LbmFieldResult, Vec<f32>) {
    let nx = case.nx as usize;
    let ny = case.ny as usize;
    let w19: [f64; 19] = [
        1.0 / 3.0,
        1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    ];
    let odd_steps = total_steps % 2 == 1;
    let mut f = vec![0.0_f32; 19 * nc];
    for q in 0..19 {
        let src_q = if odd_steps && q > 0 {
            if q % 2 == 1 { q + 1 } else { q - 1 }
        } else {
            q
        };
        for idx in 0..nc {
            let v: f32 = if src_q < 10 {
                let off = (src_q * nc + idx) * elem_bytes as usize;
                decode_stored(lo_bytes, off, use_f16) + if use_f16 { w19[src_q] as f32 } else { 0.0 }
            } else {
                let off = ((src_q - 10) * nc + idx) * elem_bytes as usize;
                decode_stored(hi_bytes, off, use_f16) + if use_f16 { w19[src_q] as f32 } else { 0.0 }
            };
            f[q * nc + idx] = v;
        }
    }
    let mut rho_by_y = vec![0.0_f64; ny];
    let mut ux_by_y = vec![0.0_f64; ny];
    let mut cnt_by_y = vec![0.0_f64; ny];
    let mut total_mass = 0.0_f64;
    let mut sum_ux = 0.0_f64;
    let mut sum_uy_abs = 0.0_f64;
    let mut n_fluid = 0.0_f64;
    let mut max_speed = 0.0_f64;
    let mut fl = 0.0_f64;
    for v in &f {
        fl += (*v as f64) * (*v as f64);
    }
    let mut ux_cell = vec![0.0_f64; nc];
    let mut collapsed = 0_usize;
    for idx in 0..nc {
        let flag = case.flags[idx];
        if flag == 1 || flag == 2 {
            continue;
        }
        let y = (idx / nx) % ny;
        let mut rho = 0.0_f64;
        let mut jx = 0.0_f64;
        let mut jy = 0.0_f64;
        let mut jz = 0.0_f64;
        for q in 0..19 {
            let v = f[q * nc + idx] as f64;
            rho += v;
            jx += v * CX19[q] as f64;
            jy += v * CY19[q] as f64;
            jz += v * CZ19[q] as f64;
        }
        // A collapsed cell (non-finite or below `MIN_LATTICE_RHO`) is left at
        // rest and counted. Dividing by a floor would turn `rho = 1e-20` into a
        // velocity of order `1e14` and report it in `max_speed` as though it had
        // been measured.
        if !rho.is_finite() || rho < blackbird_core::lattice::MIN_LATTICE_RHO {
            collapsed += 1;
            ux_cell[idx] = 0.0;
            continue;
        }
        let ir = 1.0 / rho;
        let ux = jx * ir;
        let uy = jy * ir;
        let uz = jz * ir;
        ux_cell[idx] = ux;
        total_mass += rho;
        sum_ux += ux;
        sum_uy_abs += uy.abs();
        n_fluid += 1.0;
        max_speed = max_speed.max((ux * ux + uy * uy + uz * uz).sqrt());
        rho_by_y[y] += rho;
        ux_by_y[y] += ux;
        cnt_by_y[y] += 1.0;
    }
    let mut rms_fluct = 0.0_f64;
    for (idx, (ux, flag)) in ux_cell.iter().zip(case.flags.iter()).enumerate() {
        if *flag == 1 || *flag == 2 {
            continue;
        }
        let y = (idx / nx) % ny;
        let mean_y = if cnt_by_y[y] > 0.0 { ux_by_y[y] / cnt_by_y[y] } else { 0.0 };
        let d = ux - mean_y;
        rms_fluct += d * d;
    }
    rms_fluct = (rms_fluct / n_fluid.max(1.0)).sqrt();
    for y in 0..ny {
        if cnt_by_y[y] > 0.0 {
            rho_by_y[y] /= cnt_by_y[y];
            ux_by_y[y] /= cnt_by_y[y];
        }
    }
    let result = LbmFieldResult {
        adapter_name: report.name.clone(),
        use_f16,
        fp16_scheme: fp16_scheme.to_string(),
        collision: case.collision.as_str().to_string(),
        steps: case.steps,
        elapsed_ms: 0.0,
        mlups: 0.0,
        mean_rho: if n_fluid > 0.0 { total_mass / n_fluid } else { 0.0 },
        total_mass,
        mean_ux: if n_fluid > 0.0 { sum_ux / n_fluid } else { 0.0 },
        mean_abs_uy: sum_uy_abs / n_fluid.max(1.0),
        ux_by_y,
        rho_by_y,
        max_speed,
        rms_fluct,
        f_l2: fl.sqrt(),
        collapsed_cells: collapsed,
    };
    (result, f)
}

/// Fresh case run that also returns the raw checkpoint (Job 8).
fn run_checkpointed_inner(
    case: &LbmCase,
    cancel: &blackbird_core::CancelToken,
) -> Result<(LbmFieldResult, Vec<f32>, LbmCheckpoint), GpuError> {
    let n_cells = (case.nx as u64) * (case.ny as u64) * (case.nz as u64);
    if case.flags.len() as u64 != n_cells {
        return Err(GpuError::DeviceRequest(format!(
            "flags len {} != cells {n_cells}",
            case.flags.len()
        )));
    }
    let omega_minus: f64 = match case.collision {
        LbmCollision::Srt => case.omega,
        LbmCollision::Trt => trt_omega_minus(case.omega)
            .map_err(|e| GpuError::DeviceRequest(format!("TRT setup: {e}")))?,
    };
    let report = probe_gpu()?;
    let use_f16 = report.supports_f16 && !case.force_fp32;
    let bytes_per_cell: u64 = if use_f16 { 55 } else { 96 };
    let _plan = validate_lattice_budget(case.nx as u64, case.ny as u64, case.nz as u64, bytes_per_cell)?;
    let fp16_scheme = if use_f16 {
        "fp16_shifted_by_weight"
    } else if case.force_fp32 {
        "fp32_forced"
    } else {
        "fp32_no_sh16"
    };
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
    let elem_bytes: u64 = if use_f16 { 2 } else { 4 };
    let nb = |n: u64| device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lbm_ckpt"),
        size: aligned_buffer_bytes(n, elem_bytes),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let (buf_lo, buf_hi) = (nb(10 * n_cells), nb(9 * n_cells));
    let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lbm_ckpt_flags"),
        contents: bytemuck::cast_slice(&case.flags),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let t0 = Instant::now();
    session_run(&device, &queue, case, omega_minus, &buf_lo, &buf_hi, &flag_buf, 0, case.steps, use_f16, true, cancel)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let lo_bytes = readback_bytes(&queue, &device, &buf_lo, (10 * n_cells) as usize, elem_bytes);
    let hi_bytes = readback_bytes(&queue, &device, &buf_hi, (9 * n_cells) as usize, elem_bytes);
    let nc = n_cells as usize;
    let lo = decode_all(&lo_bytes, 10 * nc, elem_bytes, use_f16);
    let hi = decode_all(&hi_bytes, 9 * nc, elem_bytes, use_f16);
    let ckpt = LbmCheckpoint {
        nx: case.nx,
        ny: case.ny,
        nz: case.nz,
        steps_done: case.steps,
        use_f16,
        lo,
        hi,
    };
    let (mut result, f) = finish_case(case, &report, use_f16, fp16_scheme, &lo_bytes, &hi_bytes, nc, elem_bytes, case.steps);
    result.elapsed_ms = elapsed_ms;
    result.mlups =
        ((nc as f64) * (case.steps as f64) / 1e6) / (elapsed_ms / 1000.0).max(MIN_MEASURED_INTERVAL_S);
    Ok((result, f, ckpt))
}

/// Run a general Job 3 case (host flags, volume force, LES, inlet/outlet)
/// on the GPU and read the cell-average field back to host. Streaming
/// parity handling is shared with the checkpoint path (Job 8).
pub fn run_lbm_case(case: &LbmCase) -> Result<(LbmFieldResult, Vec<f32>), GpuError> {
    run_lbm_case_cancellable(case, &blackbird_core::CancelToken::never())
}

/// [`run_lbm_case`] with cooperative cancellation; see
/// [`run_lbm_case_checkpointed_cancellable`].
pub fn run_lbm_case_cancellable(
    case: &LbmCase,
    cancel: &blackbird_core::CancelToken,
) -> Result<(LbmFieldResult, Vec<f32>), GpuError> {
    let (result, f, _ckpt) = run_checkpointed_inner(case, cancel)?;
    Ok((result, f))
}
/// f32 value to IEEE binary16 bits (host encode for FP16 uploads).
/// Round-to-nearest-even on the mantissa, same tie rule as the GPU
/// hardware cast, so a checkpoint store is bit-exact.
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x800000;
        let shift = 14 - e;
        let mut half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    let mut half = ((e as u32) << 10) | (frac >> 13);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// IEEE binary16 bits to f32 value (host decode for FP16 readback).
fn f16_to_f32_bits(h: u16) -> f32 {

    let sign = ((h >> 15) & 1) as u32;

    let exp = ((h >> 10) & 0x1f) as i32;

    let frac = (h & 0x3ff) as u32;

    let bits: u32 = if exp == 0 {

        if frac == 0 {

            sign << 31

        } else {

            // subnormal: value = frac/1024 * 2^-14

            let v = (frac as f32) / 1024.0 * f32::powi(2.0, -14);

            return if sign == 1 { -v } else { v };

        }

    } else if exp == 31 {

        (sign << 31) | (0xff << 23) | (frac << 13)

    } else {

        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)

    };

    f32::from_bits(bits)

}



#[cfg(test)]
mod tests {

    use super::*;



    #[test]
    fn trt_magic_parameter_holds() {

        for omega_plus in [0.6_f64, 1.0, 1.2, 1.7, 1.9] {

            let omega_minus = trt_omega_minus(omega_plus).expect("valid omega_plus");

            let lambda = (1.0 / omega_plus - 0.5) * (1.0 / omega_minus - 0.5);

            assert!(

                (lambda - TRT_MAGIC_LAMBDA).abs() < 1e-12,

                "omega_plus={omega_plus} omega_minus={omega_minus} lambda={lambda}"

            );

            assert!(omega_minus > 0.0 && omega_minus < 2.0);

        }

    }



    #[test]
    fn trt_rejects_invalid_omega_plus() {

        assert!(trt_omega_minus(0.0).is_err());

        assert!(trt_omega_minus(2.0).is_err());

        assert!(trt_omega_minus(2.5).is_err());

        assert!(trt_omega_minus(-1.0).is_err());

    }



    #[test]
    fn trt_reduces_to_srt_when_rates_equal() {

        let (f_pos, f_neg) = (0.11_f64, 0.03_f64);

        let (feq_pos, feq_neg) = (0.09_f64, 0.05_f64);

        let w = 1.234;

        let (a, b) = trt_collide_pair(f_pos, f_neg, feq_pos, feq_neg, w, w);

        assert!((a - (f_pos - w * (f_pos - feq_pos))).abs() < 1e-15);

        assert!((b - (f_neg - w * (f_neg - feq_neg))).abs() < 1e-15);

    }



    #[test]
    fn trt_conserves_pair_mass() {

        let omega_minus = trt_omega_minus(1.2).expect("valid");

        let (a, b) = trt_collide_pair(0.11, 0.03, 0.09, 0.05, 1.2, omega_minus);

        // Symmetric relaxation preserves pair sum change vs equilibrium sum

        // only through the symmetric rate; total mass change below is the

        // plain SRT identity checked by direct algebra:

        // (a+b) = (f_pos+f_neg) - w+ * ((f_pos+f_neg) - (feq_pos+feq_neg))

        let expect = (0.11 + 0.03) - 1.2 * ((0.11 + 0.03) - (0.09 + 0.05));

        assert!((a + b - expect).abs() < 1e-15, "{} vs {}", a + b, expect);

        assert!(omega_minus > 0.0 && omega_minus < 2.0);

    }



        #[test]
    fn f32_f16_roundtrip_is_exact_for_stored_values() {
        // Every FP16 bit pattern decodes to an f32 that re-encodes to the
        // same pattern: the property the Job 8 checkpoint restore needs.
        for h in 0..=u16::MAX {
            let v = f16_to_f32_bits(h);
            if v.is_nan() || v.is_infinite() {
                continue;
            }
            let back = f32_to_f16_bits(v);
            // -0.0 may collapse to +0.0 pattern 0x8000 handled by sign;
            // exactness required only for finite non-zero magnitudes.
            assert_eq!(back, h, "roundtrip failed for {h:#06x} via {v}");
        }
    }

    #[test]
    fn checkpoint_hash_depends_on_state() {
        let a = LbmCheckpoint { nx: 2, ny: 2, nz: 2, steps_done: 3, use_f16: true, lo: vec![0.1; 80], hi: vec![0.2; 72] };
        let mut b = a.clone();
        assert_eq!(a.state_hash(), b.state_hash());
        b.lo[0] = 0.1000001;
        assert_ne!(a.state_hash(), b.state_hash());
    }

    #[test]
    fn trt_differs_from_srt_when_rates_differ() {

        let omega_minus = trt_omega_minus(1.2).expect("valid");

        assert!((omega_minus - 1.2).abs() > 0.1);

        let (a, _) = trt_collide_pair(0.11, 0.03, 0.09, 0.05, 1.2, omega_minus);

        let srt_pos = 0.11 - 1.2 * (0.11 - 0.09);

        assert!((a - srt_pos).abs() > 1e-6, "TRT must differ from SRT here");

    }

    /// Allocation-level pin for cycle-10 bug #5, independent of any GPU
    /// adapter: every buffer size the bench/case/checkpoint paths request
    /// must be 4-aligned, odd dims included, and even/FP32 sizes must not
    /// grow.
    #[test]
    fn odd_cell_buffer_sizes_are_four_aligned() {
        for dim in [1u64, 63, 185] {
            let n_cells = dim * dim * dim;
            // Pre-fix FP16 f_hi size was 18*n_cells, 2 mod 4 for odd n.
            assert_eq!((9 * n_cells * 2) % 4, 2, "dim {dim}");
            assert_eq!(aligned_buffer_bytes(9 * n_cells, 2), 9 * n_cells * 2 + 2);
            assert_eq!(aligned_buffer_bytes(10 * n_cells, 2), 10 * n_cells * 2);
            assert_eq!(aligned_buffer_bytes(9 * n_cells, 4), 9 * n_cells * 4);
            assert_eq!(aligned_buffer_bytes(10 * n_cells, 4), 10 * n_cells * 4);
        }
        // Even cell counts are untouched in both storage modes.
        for n_cells in [32u64 * 32 * 32, 128 * 128 * 128, 2] {
            assert_eq!(aligned_buffer_bytes(9 * n_cells, 2), 9 * n_cells * 2);
            assert_eq!(aligned_buffer_bytes(9 * n_cells, 4), 9 * n_cells * 4);
        }
    }

    /// Cycle-10 bug #5: an odd cell count makes the FP16 `f_hi` buffer
    /// 18*n bytes (2 mod 4), which wgpu validation rejects. The bench must
    /// run odd dims, not panic. Skips only when no adapter exists at all;
    /// an adapter without FP16 takes the FP32 path, which was never broken.
    #[test]
    fn odd_dim_bench_runs_without_alignment_panic() {
        match run_lbm_gpu_bench(63, 63, 63, 1) {
            Ok(res) => {
                assert_eq!((res.nx, res.ny, res.nz), (63, 63, 63));
                assert!(res.mlups.is_finite() && res.mlups > 0.0, "{res:?}");
                assert_eq!(res.f_hi_buffer_bytes % 4, 0, "{res:?}");
                assert_eq!(
                    res.buffer_padding_bytes,
                    if res.use_f16 { 2 } else { 0 },
                    "{res:?}"
                );
            }
            Err(GpuError::NoAdapter) => {
                eprintln!("odd_dim_bench: no GPU adapter, skipping live leg");
            }
            Err(e) => panic!("odd-dim bench refused by name is not acceptable here: {e}"),
        }
    }

    #[test]
    fn chunk_planner_starts_at_one_step_and_scales_to_the_target() {
        let mut planner = GpuChunkPlanner::new();
        assert_eq!(planner.take(200_000), 1);
        // A 1-step chunk that took 1 ms scales toward 100 steps but
        // growth is capped at 4x per chunk.
        planner.observe(1, Duration::from_millis(1));
        assert_eq!(planner.take(200_000), 4);
        planner.observe(4, Duration::from_millis(4));
        assert_eq!(planner.take(200_000), 16);
        planner.observe(16, Duration::from_millis(16));
        assert_eq!(planner.take(200_000), 64);
        // At the target duration the size holds.
        planner.observe(64, Duration::from_millis(64));
        assert_eq!(planner.take(200_000), 100);
        planner.observe(100, GPU_CHUNK_TARGET);
        assert_eq!(planner.take(200_000), 100);
        // Never more than remains.
        assert_eq!(planner.take(7), 7);
    }

    #[test]
    fn chunk_planner_shrinks_uncapped_on_a_slow_chunk() {
        let mut planner = GpuChunkPlanner::new();
        planner.observe(1, Duration::from_millis(1));
        planner.observe(4, Duration::from_millis(4));
        assert_eq!(planner.take(200_000), 16);
        // 16 steps taking 8 s (a software renderer under load) drops
        // straight back to single steps: cancel latency is then one
        // step, the floor no chunking can beat.
        planner.observe(16, Duration::from_secs(8));
        assert_eq!(planner.take(200_000), 1);
        planner.observe(1, Duration::from_millis(600));
        assert_eq!(planner.take(200_000), 1);
    }

    /// The cycle-3 sweep FAIL, as a test: cancelling a long bench
    /// after submission must return promptly (bounded by one chunk),
    /// not after the whole 200,000-step submission. Skips only when
    /// no adapter exists at all.
    #[test]
    fn cancelling_a_long_bench_after_submission_is_bounded() {
        let token = blackbird_core::CancelToken::new();
        let solver_token = token.clone();
        let handle = std::thread::spawn(move || {
            run_lbm_gpu_bench_cancellable(64, 64, 64, 200_000, &solver_token)
        });
        // Long enough that adapter/shader setup has finished and
        // steps are actually submitted when the cancel lands.
        std::thread::sleep(Duration::from_secs(4));
        let cancel_at = Instant::now();
        token.cancel();
        let result = handle.join().expect("bench thread panicked");
        let latency = cancel_at.elapsed();
        match result {
            Err(GpuError::NoAdapter) => {
                eprintln!("bench cancel: no GPU adapter, skipping live leg");
            }
            Err(GpuError::Cancelled(msg)) => {
                eprintln!("bench cancel latency {latency:?}: {msg}");
                assert!(msg.contains("submitted chunks"), "message: {msg}");
                assert!(
                    latency < Duration::from_secs(10),
                    "cancel took {latency:?}; chunking must bound it well under the whole bench"
                );
            }
            other => panic!("expected a bounded cancellation, got {other:?}"),
        }
    }

    /// Chunked submission must not change the dispatch sequence:
    /// a continuous run and a checkpoint split at an odd step
    /// (which exercises the parity swap in `session_run`) produce
    /// bit-identical fields and checkpoint state. Skips only when
    /// no adapter exists at all.
    #[test]
    fn chunked_case_checkpoint_split_matches_continuous_bit_for_bit() {
        let mk = |steps: u32| {
            LbmCase::new(16, 12, 8, steps, LbmCase::channel_flags(16, 12, 8))
        };
        let continuous = match run_lbm_case_checkpointed(&mk(21)) {
            Ok(v) => v,
            Err(GpuError::NoAdapter) => {
                eprintln!("checkpoint split: no GPU adapter, skipping live leg");
                return;
            }
            Err(e) => panic!("continuous run failed: {e}"),
        };
        let (_r, _f, mid) = run_lbm_case_checkpointed(&mk(9)).expect("first leg");
        let split = run_lbm_case_from_checkpoint(&mk(12), &mid).expect("second leg");
        assert_eq!(continuous.1, split.1, "field differs after checkpoint split");
        assert_eq!(continuous.2.lo, split.2.lo, "checkpoint lo differs");
        assert_eq!(continuous.2.hi, split.2.hi, "checkpoint hi differs");
        assert_eq!(continuous.2.steps_done, split.2.steps_done);
    }

    /// The general case runner (`session_run`) used to submit each
    /// body-force half as one buffer; cancelling a long case must now
    /// return within about one chunk, naming the step reached. Skips
    /// only when no adapter exists at all.
    #[test]
    fn cancelling_a_long_lbm_case_is_bounded() {
        let token = blackbird_core::CancelToken::new();
        let solver_token = token.clone();
        let handle = std::thread::spawn(move || {
            let case = LbmCase::new(32, 32, 32, 200_000, LbmCase::channel_flags(32, 32, 32));
            run_lbm_case_cancellable(&case, &solver_token)
        });
        std::thread::sleep(Duration::from_secs(4));
        let cancel_at = Instant::now();
        token.cancel();
        let result = handle.join().expect("case thread panicked");
        let latency = cancel_at.elapsed();
        match result {
            Err(GpuError::NoAdapter) => {
                eprintln!("case cancel: no GPU adapter, skipping live leg");
            }
            Err(GpuError::Cancelled(msg)) => {
                eprintln!("case cancel latency {latency:?}: {msg}");
                assert!(msg.contains("GPU LBM case"), "message: {msg}");
                assert!(msg.contains("submitted chunks"), "message: {msg}");
                assert!(
                    latency < Duration::from_secs(10),
                    "cancel took {latency:?}; chunking must bound it well under the whole case"
                );
            }
            other => panic!("expected a bounded cancellation, got {other:?}"),
        }
    }

}

