//! Server configuration, read from a TOML file (see `config/serve.toml`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

/// Port of the alignment gRPC service: next to the orchestrator's 50051, outside its range of defaults.
pub const DEFAULT_LISTEN: &str = "[::1]:50061";

/// Port of the Prometheus metrics endpoint.
pub const DEFAULT_METRICS_LISTEN: &str = "[::1]:9461";

/// Prefix of a `listen` address that means a Unix domain socket path.
pub const UNIX_PREFIX: &str = "unix:";

/// Queued requests beyond this are rejected with `RESOURCE_EXHAUSTED`. 1024 requests is several seconds of
/// encoder work even with short segments, longer than the orchestrator should wait.
pub const DEFAULT_MAX_QUEUE: usize = 1024;

fn default_listen() -> String {
    DEFAULT_LISTEN.to_string()
}

fn default_metrics_listen() -> String {
    DEFAULT_METRICS_LISTEN.to_string()
}

fn default_models_dir() -> PathBuf {
    PathBuf::from(crate::model_compilation::manifest::DEFAULT_MODELS_DIR)
}

fn default_max_queue() -> usize {
    DEFAULT_MAX_QUEUE
}

fn default_true() -> bool {
    true
}

/// Threads for alignment and response building: the cores not driving the GPU.
fn default_align_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(1).max(1))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Directory of the downloaded model files (for `tokens.txt`).
    #[serde(default = "default_models_dir")]
    pub models_dir: PathBuf,
    /// Engine directory with `engine.plan` and `engine.json`.
    pub engine: PathBuf,
    /// `host:port` or `unix:/path/to.sock`.
    #[serde(default = "default_listen")]
    pub listen: String,
    /// `host:port` of the Prometheus text endpoint.
    #[serde(default = "default_metrics_listen")]
    pub metrics_listen: String,
    /// Replay encoder passes through CUDA graphs.
    #[serde(default = "default_true")]
    pub cuda_graphs: bool,
    #[serde(default = "default_max_queue")]
    pub max_queue: usize,
    #[serde(default = "default_align_threads")]
    pub align_threads: usize,
    /// Where forced alignment runs.
    #[serde(default)]
    pub alignment: AlignmentDevice,
}

/// Where forced alignment runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlignmentDevice {
    /// cuTile kernels on the engine's stream; transcripts too long for the GPU trellis fall back to the CPU.
    #[default]
    Gpu,
    /// CPU thread pool over downloaded logits.
    Cpu,
}

impl ServerConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}
