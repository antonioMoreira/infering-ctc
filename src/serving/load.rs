//! Load generator: replays bursts of concurrent alignment requests from the evaluation set against a running
//! server, checks the returned word times against the reference timings, and reports client-side latency
//! and throughput.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use hdrhistogram::Histogram;
use tonic::transport::{Channel, Endpoint, Uri};

use super::config::{DEFAULT_LISTEN, UNIX_PREFIX};
use super::rpc::proto::AlignRequest;
use super::rpc::proto::aligner_client::AlignerClient;
use crate::acoustic_frontend::{I16_FULL_SCALE, read_wav};
use crate::evaluation::{self, BoundaryErrors, DEFAULT_EVAL_DIR, HypWord, MS_PER_SECOND};

/// Latency histogram bound: 60 s in microseconds.
const MAX_LATENCY_US: u64 = 60_000_000;
/// Significant digits of the latency histogram.
const HISTOGRAM_PRECISION: u8 = 3;
/// Microseconds per millisecond.
const US_PER_MS: f64 = 1000.0;
/// Largest gRPC message the client accepts: a 40 s response with tokens is well under 16 MiB.
const MAX_MESSAGE_BYTES: usize = 16 << 20;

#[derive(Debug, clap::Args)]
pub struct LoadArgs {
    /// Server address: `host:port` or `unix:/path`.
    #[arg(long, default_value = DEFAULT_LISTEN)]
    pub addr: String,
    #[arg(long, default_value = DEFAULT_EVAL_DIR)]
    pub eval_dir: PathBuf,
    /// Number of bursts.
    #[arg(long, default_value_t = 10)]
    pub bursts: usize,
    /// Concurrent requests per burst.
    #[arg(long, default_value_t = 64)]
    pub burst_size: usize,
    /// Pause between bursts in milliseconds (0: next burst as soon as the previous one is answered).
    #[arg(long, default_value_t = 0)]
    pub pause_ms: u64,
    /// Fire the next burst without waiting for the previous one to finish (open loop).
    #[arg(long)]
    pub open_loop: bool,
}

/// Connects to `host:port` or `unix:/path`.
pub async fn connect(addr: &str) -> Result<AlignerClient<Channel>> {
    let channel = if let Some(path) = addr.strip_prefix(UNIX_PREFIX) {
        let path = path.to_string();
        // The URI is ignored by the connector; tonic needs a syntactically valid one.
        Endpoint::try_from("http://[::1]:0")?
            .connect_with_connector(tower::service_fn(move |_: Uri| {
                let path = path.clone();
                async move { tokio::net::UnixStream::connect(path).await.map(hyper_util::rt::TokioIo::new) }
            }))
            .await?
    } else {
        Endpoint::from_shared(format!("http://{addr}"))?.connect().await?
    };
    Ok(AlignerClient::new(channel)
        .max_decoding_message_size(MAX_MESSAGE_BYTES)
        .max_encoding_message_size(MAX_MESSAGE_BYTES))
}

struct LoadClip {
    clip: evaluation::Clip,
    pcm: Vec<u8>,
    seconds: f64,
}

pub fn run(args: LoadArgs) -> Result<()> {
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(run_async(args))
}

async fn run_async(args: LoadArgs) -> Result<()> {
    let clips = evaluation::load_clips(&args.eval_dir, None)?;
    if clips.is_empty() {
        bail!("no clips in {}", args.eval_dir.display());
    }
    let clips: Arc<Vec<LoadClip>> = Arc::new(
        clips
            .into_iter()
            .map(|clip| {
                let audio = read_wav(&clip.wav)?;
                let pcm = audio
                    .samples
                    .iter()
                    .flat_map(|&s| {
                        ((s * I16_FULL_SCALE).round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16)
                            .to_le_bytes()
                    })
                    .collect();
                Ok(LoadClip { seconds: audio.duration_seconds(), clip, pcm })
            })
            .collect::<Result<_>>()?,
    );
    let client = connect(&args.addr).await.with_context(|| format!("connecting to {}", args.addr))?;
    let info = client.clone().info(super::rpc::proto::InfoRequest {}).await?.into_inner();
    println!(
        "server: {} {} on {} (TensorRT {}), buckets {:?} s, batch sizes {:?}",
        info.model, info.precision, info.gpu, info.tensorrt_version, info.bucket_seconds, info.bucket_batch_sizes
    );

    let started = Instant::now();
    let mut handles = Vec::new();
    let mut next_clip = 0usize;
    let mut burst_handles = Vec::new();
    for burst in 0..args.bursts {
        for _ in 0..args.burst_size {
            let index = next_clip % clips.len();
            next_clip += 1;
            let mut client = client.clone();
            let clips = clips.clone();
            burst_handles.push(tokio::spawn(async move {
                let c = &clips[index];
                let sent = Instant::now();
                let response = client
                    .align(AlignRequest {
                        request_id: format!("{burst}-{index}"),
                        pcm_s16le: c.pcm.clone(),
                        sample_rate: crate::acoustic_frontend::SAMPLE_RATE,
                        transcript: c.clip.transcript.clone(),
                        language: c.clip.lang.clone(),
                        include_tokens: false,
                    })
                    .await;
                (index, sent.elapsed(), response.map(|r| r.into_inner()))
            }));
        }
        if !args.open_loop {
            handles.append(&mut futures_join(&mut burst_handles).await);
        }
        if args.pause_ms > 0 {
            tokio::time::sleep(Duration::from_millis(args.pause_ms)).await;
        }
    }
    handles.append(&mut futures_join(&mut burst_handles).await);
    let wall = started.elapsed().as_secs_f64();

    let mut latency = Histogram::<u64>::new_with_max(MAX_LATENCY_US, HISTOGRAM_PRECISION)?;
    let mut errors = BoundaryErrors::default();
    let (mut ok, mut failed, mut audio, mut batch_sum, mut queue_ms) = (0usize, 0usize, 0.0, 0usize, 0.0);
    for (index, elapsed, response) in handles {
        match response {
            Ok(r) => {
                ok += 1;
                audio += clips[index].seconds;
                latency.saturating_record((elapsed.as_secs_f64() * MS_PER_SECOND * US_PER_MS) as u64);
                let hyp: Vec<HypWord> = r
                    .words
                    .iter()
                    .filter(|w| w.aligned)
                    .map(|w| HypWord { text: w.text.clone(), start: w.start_seconds, end: w.end_seconds })
                    .collect();
                errors.extend(&evaluation::boundary_errors(&hyp, &clips[index].clip.reference));
                if let Some(t) = r.timings {
                    batch_sum += t.batch_size as usize;
                    queue_ms += t.queue_ms;
                }
            }
            Err(status) => {
                failed += 1;
                if failed <= 5 {
                    eprintln!("request failed: {status}");
                }
            }
        }
    }
    let ms = |q: f64| latency.value_at_quantile(q) as f64 / US_PER_MS;
    let stats = evaluation::error_stats(&errors.all());
    println!(
        "{ok} ok, {failed} failed in {wall:.2} s: {:.1} requests/s, {:.1} audio s/s",
        ok as f64 / wall,
        audio / wall
    );
    println!(
        "latency ms: p50 {:.1}, p90 {:.1}, p99 {:.1}, max {:.1}",
        ms(0.5),
        ms(0.9),
        ms(0.99),
        latency.max() as f64 / US_PER_MS
    );
    println!(
        "mean batch size seen by requests {:.1}, mean queue wait {:.1} ms",
        batch_sum as f64 / ok.max(1) as f64,
        queue_ms / ok.max(1) as f64
    );
    println!(
        "correctness vs reference: {} boundaries, mean {:.1} ms, median {:.1} ms, within {:.0} ms {:.1}%",
        stats.count,
        stats.mean_ms,
        stats.median_ms,
        evaluation::TOLERANCES_SECONDS[evaluation::HEADLINE_TOLERANCE] * MS_PER_SECOND,
        stats.within[evaluation::HEADLINE_TOLERANCE].1 * evaluation::PERCENT
    );
    if failed > 0 {
        bail!("{failed} requests failed");
    }
    Ok(())
}

type Outcome = (usize, Duration, Result<super::rpc::proto::AlignResponse, tonic::Status>);

async fn futures_join(handles: &mut Vec<tokio::task::JoinHandle<Outcome>>) -> Vec<Outcome> {
    let mut out = Vec::with_capacity(handles.len());
    for h in handles.drain(..) {
        if let Ok(o) = h.await {
            out.push(o);
        }
    }
    out
}
