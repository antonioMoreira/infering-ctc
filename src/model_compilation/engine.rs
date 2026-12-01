//! TensorRT engine building: one optimization profile per length bucket, written with a JSON manifest that
//! the server reads to know the buckets.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use super::manifest::ModelId;
use crate::acoustic_frontend::SAMPLE_RATE;
use crate::acoustic_model::{INPUT_NAME, MAX_AUDIO_SAMPLES, num_frames};

/// Default directory for built engines, relative to the repository root.
pub const DEFAULT_ENGINES_DIR: &str = "engines";

/// File name of a serialized engine.
pub const ENGINE_FILE: &str = "engine.plan";

/// File name of the engine's manifest.
pub const ENGINE_MANIFEST_FILE: &str = "engine.json";

/// Encoder frames (20 ms each) one batch may hold, summed over its items at their bucket length. It bounds
/// the logits buffer (frames × vocabulary × 4 bytes ≈ 314 MB for 8000 frames and ~9.8k tokens) and the
/// activation memory, so engines fit in the GPU memory vLLM leaves free. 8000 frames is 160 s of audio:
/// four 40 s segments.
pub const DEFAULT_FRAME_BUDGET: usize = 8_000;

/// Default bucket upper bounds in seconds, chosen from the evaluation set's durations
/// (`docs/measurements-v1.md`): short, typical and long segments, and the 40 s model limit.
pub const DEFAULT_BUCKET_SECONDS: [f64; 5] = [8.0, 12.0, 16.0, 24.0, 40.0];

/// TensorRT workspace pool limit: 4 GiB is plenty for tactic selection on a 300M–1B encoder and leaves
/// room next to vLLM.
pub const DEFAULT_WORKSPACE_BYTES: u64 = 4 << 30;

/// Precision TensorRT may use in addition to FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    Fp32,
    Fp16,
    Bf16,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::Fp32 => "fp32",
            Precision::Fp16 => "fp16",
            Precision::Bf16 => "bf16",
        }
    }

    fn flags(self) -> u32 {
        match self {
            Precision::Fp32 => 0,
            Precision::Fp16 => tensorrt_sys::PRECISION_FP16,
            Precision::Bf16 => tensorrt_sys::PRECISION_BF16,
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Precision {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "fp32" => Ok(Precision::Fp32),
            "fp16" => Ok(Precision::Fp16),
            "bf16" => Ok(Precision::Bf16),
            _ => bail!("unknown precision {s:?}; expected fp32, fp16 or bf16"),
        }
    }
}

/// A length bucket: requests up to `max_samples` are padded to exactly `max_samples` and batched up to
/// `max_batch` per encoder pass. Each bucket is one optimization profile with a fixed length, so its
/// kernels are tuned for that shape and it can be captured in CUDA graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bucket {
    pub max_samples: usize,
    pub max_batch: usize,
}

impl Bucket {
    pub fn frames(&self) -> usize {
        num_frames(self.max_samples)
    }

    pub fn seconds(&self) -> f64 {
        self.max_samples as f64 / f64::from(SAMPLE_RATE)
    }
}

/// Buckets with upper bounds `seconds` and batch sizes from `frame_budget`.
pub fn buckets(seconds: &[f64], frame_budget: usize) -> Result<Vec<Bucket>> {
    let mut out: Vec<Bucket> = Vec::new();
    for &s in seconds {
        let max_samples = (s * f64::from(SAMPLE_RATE)).round() as usize;
        if max_samples > MAX_AUDIO_SAMPLES {
            bail!("bucket of {s} s exceeds the model's {MAX_AUDIO_SAMPLES} samples");
        }
        if out.last().is_some_and(|b| b.max_samples >= max_samples) {
            bail!("bucket bounds must increase: {seconds:?}");
        }
        let max_batch = (frame_budget / num_frames(max_samples)).max(1);
        out.push(Bucket { max_samples, max_batch });
    }
    if out.is_empty() {
        bail!("no buckets");
    }
    Ok(out)
}

/// Written next to each engine: what it was built from and its buckets (profile `i` is bucket `i`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineManifest {
    pub model: ModelId,
    pub precision: Precision,
    pub fp32_normalization: bool,
    pub tensorrt_version: String,
    pub gpu: String,
    pub compute_capability: (i32, i32),
    pub vocab_size: usize,
    pub buckets: Vec<Bucket>,
    pub build_seconds: f64,
}

impl EngineManifest {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join(ENGINE_MANIFEST_FILE);
        let text = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Ok(serde_json::from_str(&text)?)
    }
}

/// Where an engine for `model` and `precision` lives.
pub fn engine_dir(engines_dir: &Path, model: ModelId, precision: Precision, fp32_normalization: bool) -> PathBuf {
    let suffix = if fp32_normalization && precision != Precision::Fp32 { "-fp32norm" } else { "" };
    engines_dir.join(model.name()).join(format!("{precision}{suffix}"))
}

/// Settings of one engine build.
#[derive(Debug, Clone)]
pub struct BuildRequest {
    pub model: ModelId,
    pub onnx_path: PathBuf,
    pub out_dir: PathBuf,
    pub precision: Precision,
    pub fp32_normalization: bool,
    pub buckets: Vec<Bucket>,
    pub vocab_size: usize,
    pub workspace_bytes: u64,
    pub optimization_level: Option<i32>,
}

/// Builds and writes the engine and its manifest.
pub fn build(req: &BuildRequest) -> Result<EngineManifest> {
    fs::create_dir_all(&req.out_dir)?;
    let profiles: Vec<tensorrt_sys::Profile> = req
        .buckets
        .iter()
        .map(|b| {
            let len = b.max_samples as i64;
            tensorrt_sys::Profile {
                input_name: INPUT_NAME.to_string(),
                min: vec![1, len],
                opt: vec![b.max_batch as i64, len],
                max: vec![b.max_batch as i64, len],
            }
        })
        .collect();
    let options = tensorrt_sys::BuildOptions {
        precision_flags: req.precision.flags(),
        fp32_normalization: req.fp32_normalization,
        workspace_bytes: Some(req.workspace_bytes),
        optimization_level: req.optimization_level,
    };
    let device = tensorrt_sys::cuda::device_info()?;
    let started = std::time::Instant::now();
    tensorrt_sys::build_engine_from_onnx(&req.onnx_path, &options, &profiles, &req.out_dir.join(ENGINE_FILE))?;
    let manifest = EngineManifest {
        model: req.model,
        precision: req.precision,
        fp32_normalization: req.fp32_normalization,
        tensorrt_version: tensorrt_sys::version(),
        gpu: device.name,
        compute_capability: device.compute_capability,
        vocab_size: req.vocab_size,
        buckets: req.buckets.clone(),
        build_seconds: started.elapsed().as_secs_f64(),
    };
    fs::write(req.out_dir.join(ENGINE_MANIFEST_FILE), serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_buckets_fit_budget() {
        let b = buckets(&DEFAULT_BUCKET_SECONDS, DEFAULT_FRAME_BUDGET).unwrap();
        assert_eq!(b.len(), DEFAULT_BUCKET_SECONDS.len());
        for bucket in &b {
            assert!(bucket.frames() * bucket.max_batch <= DEFAULT_FRAME_BUDGET);
        }
        assert_eq!(b.last().unwrap().max_samples, MAX_AUDIO_SAMPLES);
    }

    #[test]
    fn rejects_decreasing_buckets() {
        assert!(buckets(&[10.0, 5.0], DEFAULT_FRAME_BUDGET).is_err());
    }
}
