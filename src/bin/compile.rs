//! Offline model preparation: download and verify the pinned ONNX exports, inspect their graphs, and build
//! TensorRT engines on this GPU.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use infering_ctc::model_compilation::engine::{
    self, BuildRequest, DEFAULT_BUCKET_SECONDS, DEFAULT_ENGINES_DIR, DEFAULT_FRAME_BUDGET, DEFAULT_WORKSPACE_BYTES,
    Precision,
};
use infering_ctc::model_compilation::manifest::{DEFAULT_MODELS_DIR, ModelId};
use infering_ctc::model_compilation::{fetch, onnx_inspect};
use infering_ctc::text_normalization::Vocabulary;

#[derive(Parser)]
#[command(about)]
struct Cli {
    /// Directory of downloaded model files.
    #[arg(long, default_value = DEFAULT_MODELS_DIR)]
    models_dir: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download (if needed) and verify the model files.
    Fetch {
        /// Models to fetch; all if omitted.
        #[arg(long)]
        model: Vec<ModelId>,
    },
    /// Print a model's ONNX inputs, outputs, dynamic axes, opsets and node types.
    Inspect {
        #[arg(long)]
        model: Vec<ModelId>,
    },
    /// Build a TensorRT engine with one optimization profile per length bucket.
    Build {
        #[arg(long, default_value = "omniasr-ctc-300m")]
        model: ModelId,
        #[arg(long, default_value = "fp16")]
        precision: Precision,
        /// Keep reductions, normalizations, softmax, powers and square roots in FP32.
        #[arg(long)]
        fp32_normalization: bool,
        /// Bucket upper bounds in seconds, increasing.
        #[arg(long, value_delimiter = ',', default_values_t = DEFAULT_BUCKET_SECONDS)]
        buckets: Vec<f64>,
        /// Encoder frames per batch; sets each bucket's batch size.
        #[arg(long, default_value_t = DEFAULT_FRAME_BUDGET)]
        frame_budget: usize,
        #[arg(long, default_value_t = DEFAULT_WORKSPACE_BYTES)]
        workspace_bytes: u64,
        /// TensorRT builder optimization level (0..=5).
        #[arg(long)]
        optimization_level: Option<i32>,
        #[arg(long, default_value = DEFAULT_ENGINES_DIR)]
        engines_dir: PathBuf,
    },
}

fn models_or_all(models: Vec<ModelId>) -> Vec<ModelId> {
    if models.is_empty() { ModelId::ALL.to_vec() } else { models }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();
    let cli = Cli::parse();
    match cli.command {
        Command::Fetch { model } => {
            for m in models_or_all(model) {
                fetch::fetch_model(m, &cli.models_dir)?;
            }
        }
        Command::Inspect { model } => {
            for m in models_or_all(model) {
                println!("== {m}");
                print!("{}", onnx_inspect::inspect(&m.onnx_path(&cli.models_dir))?);
            }
        }
        Command::Build {
            model,
            precision,
            fp32_normalization,
            buckets,
            frame_budget,
            workspace_bytes,
            optimization_level,
            engines_dir,
        } => {
            let vocab = Vocabulary::load(&model.tokens_path(&cli.models_dir))?;
            let req = BuildRequest {
                model,
                onnx_path: model.onnx_path(&cli.models_dir),
                out_dir: engine::engine_dir(&engines_dir, model, precision, fp32_normalization),
                precision,
                fp32_normalization,
                buckets: engine::buckets(&buckets, frame_budget)?,
                vocab_size: vocab.len(),
                workspace_bytes,
                optimization_level,
            };
            tracing::info!(?req, "building engine");
            let manifest = engine::build(&req)?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
            println!("written to {}", req.out_dir.display());
        }
    }
    Ok(())
}
