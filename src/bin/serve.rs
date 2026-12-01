//! The CTC forced-alignment server: loads the TensorRT engine, starts the batch scheduler and serves gRPC
//! and Prometheus metrics.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use infering_ctc::acoustic_model::tensorrt::TensorRtModel;
use infering_ctc::serving::config::{AlignmentDevice, ServerConfig};
use infering_ctc::serving::metrics::Metrics;
use infering_ctc::serving::{rpc, scheduler};
use infering_ctc::text_normalization::Vocabulary;

#[derive(Parser)]
#[command(about)]
struct Cli {
    /// Server configuration file.
    #[arg(long, default_value = "config/serve.toml")]
    config: PathBuf,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();
    let config = ServerConfig::load(&Cli::parse().config)?;
    tracing::info!(?config, "starting");
    let model = TensorRtModel::load(&config.engine, config.cuda_graphs)?;
    let manifest = model.manifest.clone();
    let vocab = Arc::new(Vocabulary::load(&manifest.model.tokens_path(&config.models_dir))?);
    if vocab.len() != manifest.vocab_size {
        anyhow::bail!("tokens.txt has {} tokens, the engine {}", vocab.len(), manifest.vocab_size);
    }
    let metrics = Arc::new(Metrics::default());
    let handle = scheduler::start(
        model,
        vocab.clone(),
        metrics.clone(),
        config.max_queue,
        config.align_threads,
        config.alignment == AlignmentDevice::Gpu,
    )?;
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    runtime.block_on(async {
        let metrics_listen = config.metrics_listen.clone();
        let metrics_for_http = metrics.clone();
        let metrics_task = tokio::spawn(async move {
            if let Err(e) = rpc::serve_metrics(metrics_for_http, &metrics_listen).await {
                tracing::error!("metrics endpoint stopped: {e:#}");
            }
        });
        let service = rpc::AlignerService::new(handle, vocab, metrics, manifest);
        let result = rpc::serve(service, &config.listen).await;
        metrics_task.abort();
        result
    })
}
