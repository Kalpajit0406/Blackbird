//! Phase 1+ headless daemon (`blackbird-d`) with `apalis` SQLite job queue,
//! GPU-aware 1-job-at-a-time VRAM scheduling, and REST (`axum`) surface.
//! Design-only scaffold in Phase 0.

#[derive(Debug, Clone, Copy)]
pub struct DaemonConfig {
    pub max_concurrent_gpu_jobs: usize,
    pub bind_addr: &'static str,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            max_concurrent_gpu_jobs: 1,
            bind_addr: "127.0.0.1:7840",
        }
    }
}
