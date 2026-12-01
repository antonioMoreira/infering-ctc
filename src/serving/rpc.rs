//! The gRPC service for `inference-orchestrator` ([ADR 0017](../../docs/adr/0017-grpc-local-rpc.md)), over TCP
//! loopback or a Unix domain socket, and the Prometheus metrics endpoint.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;
use tonic::{Request, Response, Status};

use super::config::UNIX_PREFIX;
use super::metrics::Metrics;
use super::pipeline::{self, RequestError};
use super::scheduler::{Job, SchedulerHandle, SubmitError};
use crate::acoustic_frontend::{SAMPLE_RATE, pcm_s16le_to_f32, resample};
use crate::evaluation::MS_PER_SECOND;
use crate::model_compilation::engine::EngineManifest;
use crate::text_normalization::Vocabulary;

pub mod proto {
    tonic::include_proto!("infering_ctc.v1");
}

use proto::aligner_server::{Aligner, AlignerServer};
use proto::{AlignRequest, AlignResponse, InfoRequest, InfoResponse, Timings, Token, Word};

pub struct AlignerService {
    scheduler: SchedulerHandle,
    vocab: Arc<Vocabulary>,
    metrics: Arc<Metrics>,
    manifest: EngineManifest,
}

impl AlignerService {
    pub fn new(
        scheduler: SchedulerHandle,
        vocab: Arc<Vocabulary>,
        metrics: Arc<Metrics>,
        manifest: EngineManifest,
    ) -> Self {
        Self { scheduler, vocab, metrics, manifest }
    }

    fn reject(&self, status: Status) -> Status {
        self.metrics.requests_rejected.fetch_add(1, Ordering::Relaxed);
        status
    }
}

fn request_status(e: &RequestError) -> Status {
    match e {
        RequestError::AudioTooShort { .. } | RequestError::AudioTooLong { .. } => {
            Status::invalid_argument(e.to_string())
        }
        RequestError::Alignment(_) => Status::failed_precondition(e.to_string()),
    }
}

#[tonic::async_trait]
impl Aligner for AlignerService {
    async fn align(&self, request: Request<AlignRequest>) -> Result<Response<AlignResponse>, Status> {
        let arrived = Instant::now();
        let req = request.into_inner();
        let rate = if req.sample_rate == 0 { SAMPLE_RATE } else { req.sample_rate };
        let vocab = self.vocab.clone();
        // Decoding, resampling and normalization are CPU work: keep them off the async workers.
        let prepared = tokio::task::spawn_blocking(move || -> Result<_, Status> {
            let samples = pcm_s16le_to_f32(&req.pcm_s16le).map_err(|e| Status::invalid_argument(e.to_string()))?;
            let samples = resample(&samples, rate).map_err(|e| Status::invalid_argument(e.to_string()))?;
            let prepared = pipeline::prepare(samples, &req.transcript, &vocab).map_err(|e| request_status(&e))?;
            Ok((prepared, req.request_id, req.include_tokens))
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?;
        let (prepared, request_id, include_tokens) = prepared.map_err(|s| self.reject(s))?;
        let audio_seconds = prepared.waveform.len() as f64 / f64::from(SAMPLE_RATE);

        let (tx, rx) = oneshot::channel();
        self.scheduler.submit(Job { prepared, enqueued: Instant::now(), reply: tx }).map_err(|e| {
            self.reject(match e {
                SubmitError::QueueFull => Status::resource_exhausted(e.to_string()),
                SubmitError::Stopped => Status::unavailable(e.to_string()),
            })
        })?;
        let out = rx.await.map_err(|_| Status::internal("scheduler dropped the request"))?;
        let result = match out.result {
            Ok(r) => r,
            Err(e) => {
                self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                return Err(request_status(&e));
            }
        };
        let total_ms = arrived.elapsed().as_secs_f64() * MS_PER_SECOND;
        self.metrics.record_latency(total_ms, out.queue_ms);
        self.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
        let words = result
            .words
            .iter()
            .map(|w| Word {
                text: w.text.clone(),
                byte_start: w.byte_start as u32,
                byte_end: w.byte_end as u32,
                aligned: w.start.is_some(),
                start_seconds: w.start.unwrap_or_default(),
                end_seconds: w.end.unwrap_or_default(),
                score: w.score.unwrap_or_default(),
            })
            .collect();
        let tokens = if include_tokens {
            result
                .tokens
                .iter()
                .map(|t| Token {
                    token: t.token.clone(),
                    start_seconds: t.start,
                    end_seconds: t.end,
                    word_index: t.word.map_or(-1, |w| w as i32),
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Response::new(AlignResponse {
            request_id,
            words,
            tokens,
            num_frames: result.num_frames as u32,
            audio_seconds,
            path_log_prob: result.path_log_prob,
            timings: Some(Timings {
                queue_ms: out.queue_ms,
                encoder_gpu_ms: out.encoder_gpu_ms,
                align_ms: out.align_ms,
                total_ms,
                batch_size: out.batch_size as u32,
                bucket_seconds: out.bucket_seconds,
            }),
        }))
    }

    async fn info(&self, _request: Request<InfoRequest>) -> Result<Response<InfoResponse>, Status> {
        let m = &self.manifest;
        Ok(Response::new(InfoResponse {
            model: m.model.to_string(),
            precision: m.precision.to_string(),
            tensorrt_version: m.tensorrt_version.clone(),
            gpu: m.gpu.clone(),
            bucket_seconds: m.buckets.iter().map(|b| b.seconds()).collect(),
            bucket_batch_sizes: m.buckets.iter().map(|b| b.max_batch as u32).collect(),
            vocab_size: m.vocab_size as u32,
        }))
    }
}

/// Serves the aligner on `listen` (`host:port` or `unix:/path`) until Ctrl-C.
pub async fn serve(service: AlignerService, listen: &str) -> Result<()> {
    let router = tonic::transport::Server::builder().add_service(AlignerServer::new(service));
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("shutting down");
    };
    if let Some(path) = listen.strip_prefix(UNIX_PREFIX) {
        let _ = std::fs::remove_file(path);
        let listener = tokio::net::UnixListener::bind(path).with_context(|| format!("binding {path}"))?;
        tracing::info!(socket = path, "serving gRPC");
        router
            .serve_with_incoming_shutdown(tokio_stream::wrappers::UnixListenerStream::new(listener), shutdown)
            .await?;
    } else {
        let addr = listen.parse().with_context(|| format!("parsing listen address {listen}"))?;
        tracing::info!(%addr, "serving gRPC");
        router.serve_with_shutdown(addr, shutdown).await?;
    }
    Ok(())
}

/// Size of the buffer that reads (and discards) an HTTP request line and headers.
const HTTP_REQUEST_BUFFER: usize = 4096;

/// Answers every HTTP request on `listen` with the Prometheus metrics.
pub async fn serve_metrics(metrics: Arc<Metrics>, listen: &str) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(listen).await.with_context(|| format!("binding {listen}"))?;
    tracing::info!(addr = listen, "serving metrics");
    loop {
        let (mut stream, _) = listener.accept().await?;
        let metrics = metrics.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; HTTP_REQUEST_BUFFER];
            let _ = stream.read(&mut buf).await;
            let body = metrics.render();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes()).await;
        });
    }
}
