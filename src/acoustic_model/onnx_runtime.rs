//! CPU reference backend: the published ONNX file run by ONNX Runtime ([ADR 0016](../../docs/adr/0016-onnx-runtime-reference-runner.md)).
//! It is the ground truth the TensorRT engines are compared against, never a serving path.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use super::{AcousticModel, INPUT_NAME, Logits, OUTPUT_NAME, num_frames, pad_batch, split_logits};

/// Environment variable naming the ONNX Runtime shared library (set by `pixi.toml`).
pub const ORT_DYLIB_ENV: &str = "ORT_DYLIB_PATH";

static ENVIRONMENT: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

/// The process-wide ONNX Runtime environment, loading the library named by `ORT_DYLIB_ENV` on first use.
fn environment() -> Result<&'static Environment> {
    ENVIRONMENT
        .get_or_init(|| {
            let path = std::env::var(ORT_DYLIB_ENV)
                .map_err(|_| format!("{ORT_DYLIB_ENV} is not set; run through `pixi run`"))?;
            ort::init_from(&path)
                .map_err(|e| format!("loading ONNX Runtime from {path}: {e}"))?
                .with_name("infering-ctc")
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow!("{e}"))
}

/// ONNX Runtime session on the CPU.
pub struct OnnxRuntimeModel {
    session: Session,
    vocab_size: usize,
}

impl OnnxRuntimeModel {
    /// Loads `model.onnx` (and its external weights, if any) with `threads` intra-op threads.
    pub fn load(path: &Path, threads: usize, vocab_size: usize) -> Result<Self> {
        let session = Session::builder(environment()?)
            .map_err(|e| anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow!("{e}"))
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(Self { session, vocab_size })
    }

    /// Input and output names, element types and shapes as ONNX Runtime reports them.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        for input in self.session.inputs() {
            out += &format!("input  {}: {:?}\n", input.name(), input.dtype());
        }
        for output in self.session.outputs() {
            out += &format!("output {}: {:?}\n", output.name(), output.dtype());
        }
        out
    }
}

impl AcousticModel for OnnxRuntimeModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn infer(&mut self, batch: &[&[f32]]) -> Result<Vec<Logits>> {
        let padded_len = batch.iter().map(|w| w.len()).max().unwrap_or(0);
        let mut input = vec![0.0f32; batch.len() * padded_len];
        pad_batch(batch, padded_len, &mut input);
        let tensor = Tensor::from_array(([batch.len(), padded_len], input)).map_err(|e| anyhow!("{e}"))?;
        let outputs = self.session.run(ort::inputs![INPUT_NAME => tensor]).map_err(|e| anyhow!("{e}"))?;
        let (shape, data) = outputs[OUTPUT_NAME].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        let [_, frames, vocab] = dims[..] else { return Err(anyhow!("unexpected logits shape {dims:?}")) };
        if vocab as usize != self.vocab_size {
            return Err(anyhow!("model vocabulary {vocab} != tokens.txt {}", self.vocab_size));
        }
        debug_assert_eq!(frames as usize, num_frames(padded_len));
        Ok(split_logits(data, batch, frames as usize, self.vocab_size))
    }
}
