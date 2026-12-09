//! Phase 1+ headless daemon (`blackbird-d`) with `apalis` SQLite job queue,
//! GPU-aware 1-job-at-a-time VRAM scheduling, and REST (`axum`) surface.
//! Design-only scaffold in Phase 0/1.5.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ScriptsConfig {
    /// Enabled by default for local use; set false on multi-tenant network deployments.
    pub enabled: bool,
    pub default_instruction_budget: usize,
    pub default_timeout_ms: u64,
}

impl Default for ScriptsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            default_instruction_budget: 10_000_000,
            default_timeout_ms: 5_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DaemonConfig {
    pub max_concurrent_gpu_jobs: usize,
    pub bind_addr: &'static str,
    pub scripts: ScriptsConfig,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            max_concurrent_gpu_jobs: 1,
            bind_addr: "127.0.0.1:7840",
            scripts: ScriptsConfig::default(),
        }
    }
}
