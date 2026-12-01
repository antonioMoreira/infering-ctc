//! The batch scheduler: a continuously running loop in front of the single TensorRT engine.
//!
//! Each iteration takes whatever requests are queued, sorts them into length buckets, and runs one encoder
//! pass for the bucket whose oldest request has waited longest, with up to the bucket's batch size (set by
//! the frame budget at engine build time). Up to `PIPELINE_SLOTS` passes are in flight, so uploads and
//! downloads overlap with compute. Each finished pass is split into requests and aligned on a CPU pool; every
//! request is answered as soon as its own alignment finishes. There is no batching timeout: a request that
//! arrives at an idle server runs immediately.
//!
//! With GPU alignment the logits stay on the device: the cuTile kernels run on the engine's compute stream
//! and only the alignment path comes back; the CPU pool only builds responses.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use tokio::sync::{mpsc, oneshot};

use super::metrics::Metrics;
use super::pipeline::{self, AlignmentResult, Prepared, RequestError};
use crate::acoustic_model::num_frames;
use crate::acoustic_model::tensorrt::{PIPELINE_SLOTS, TensorRtModel, Ticket};
use crate::evaluation::MS_PER_SECOND;
use crate::forced_alignment::gpu::GpuAligner;
use crate::text_normalization::{NormalizedTranscript, TokenId, Vocabulary};

/// What the scheduler sends back for one request.
#[derive(Debug)]
pub struct JobOutput {
    pub result: Result<AlignmentResult, RequestError>,
    pub queue_ms: f64,
    pub encoder_gpu_ms: f64,
    pub align_ms: f64,
    pub batch_size: usize,
    pub bucket_seconds: f64,
}

/// One request in the queue.
pub struct Job {
    pub prepared: Prepared,
    pub enqueued: Instant,
    pub reply: oneshot::Sender<JobOutput>,
}

/// The request was not queued.
#[derive(Debug, thiserror::Error)]
pub enum SubmitError {
    #[error("queue full")]
    QueueFull,
    #[error("scheduler stopped")]
    Stopped,
}

/// Cloneable handle used by RPC handlers.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::Sender<Job>,
    metrics: Arc<Metrics>,
}

impl SchedulerHandle {
    pub fn submit(&self, job: Job) -> Result<(), SubmitError> {
        match self.tx.try_send(job) {
            Ok(()) => {
                self.metrics.queue_length.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => Err(SubmitError::QueueFull),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(SubmitError::Stopped),
        }
    }
}

/// Starts the scheduler thread, which owns the engine.
pub fn start(
    model: TensorRtModel,
    vocab: Arc<Vocabulary>,
    metrics: Arc<Metrics>,
    max_queue: usize,
    align_threads: usize,
    gpu_alignment: bool,
) -> Result<SchedulerHandle> {
    let (tx, rx) = mpsc::channel(max_queue);
    let pool =
        rayon::ThreadPoolBuilder::new().num_threads(align_threads).thread_name(|i| format!("align-{i}")).build()?;
    let loop_metrics = metrics.clone();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("gpu-scheduler".into()).spawn(move || {
        let mut model = model;
        // The aligner lives on the thread that drives the engine; its kernels are compiled before serving.
        let aligner = if gpu_alignment {
            let tokens: Vec<TokenId> = (0..vocab.len() as TokenId).filter(|&t| t != vocab.blank).collect();
            match GpuAligner::new().and_then(|mut a| model.warm_up_aligner(&mut a, &tokens, vocab.blank).map(|()| a)) {
                Ok(a) => Some(a),
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            }
        } else {
            None
        };
        let _ = ready_tx.send(Ok(()));
        let mut scheduler = Scheduler {
            model,
            vocab,
            metrics: loop_metrics,
            pool,
            rx,
            queues: Vec::new(),
            in_flight: VecDeque::new(),
            aligner,
        };
        if let Err(e) = scheduler.run() {
            tracing::error!("scheduler stopped: {e:#}");
        }
    })?;
    ready_rx.recv().context("scheduler thread exited during start-up")??;
    Ok(SchedulerHandle { tx, metrics })
}

/// A submitted encoder pass and the jobs it carries.
struct InFlight {
    ticket: Ticket,
    jobs: Vec<Job>,
    started: Instant,
    bucket: usize,
    /// Aligned with the GPU kernels (logits stay on the device) rather than on the CPU pool.
    on_gpu: bool,
}

struct Scheduler {
    model: TensorRtModel,
    vocab: Arc<Vocabulary>,
    metrics: Arc<Metrics>,
    pool: rayon::ThreadPool,
    rx: mpsc::Receiver<Job>,
    /// One FIFO queue per bucket.
    queues: Vec<VecDeque<Job>>,
    in_flight: VecDeque<InFlight>,
    /// GPU alignment, if enabled; batches with a transcript too long for it are aligned on the CPU.
    aligner: Option<GpuAligner>,
}

impl Scheduler {
    fn run(&mut self) -> Result<()> {
        self.queues = (0..self.model.buckets().len()).map(|_| VecDeque::new()).collect();
        loop {
            let idle = self.queues.iter().all(VecDeque::is_empty) && self.in_flight.is_empty();
            if idle {
                // Nothing to do: block until a request arrives.
                match self.rx.blocking_recv() {
                    Some(job) => self.enqueue(job),
                    None => return Ok(()),
                }
            }
            while let Ok(job) = self.rx.try_recv() {
                self.enqueue(job);
            }
            if self.in_flight.len() < PIPELINE_SLOTS
                && self.model.has_free_slot()
                && let Some(bucket) = self.pick_bucket()
            {
                self.launch(bucket)?;
                continue;
            }
            if let Some(done) = self.in_flight.pop_front() {
                self.complete(done)?;
            }
        }
    }

    fn enqueue(&mut self, job: Job) {
        // `prepare` already bounded the length by the model limit, which is the last bucket.
        let bucket = self.model.bucket_for(job.prepared.waveform.len()).unwrap_or(self.queues.len() - 1);
        self.queues[bucket].push_back(job);
    }

    /// The bucket whose oldest queued request has waited longest.
    fn pick_bucket(&self) -> Option<usize> {
        self.queues
            .iter()
            .enumerate()
            .filter_map(|(i, q)| q.front().map(|j| (i, j.enqueued)))
            .min_by_key(|&(_, t)| t)
            .map(|(i, _)| i)
    }

    fn launch(&mut self, bucket: usize) -> Result<()> {
        let max_batch = self.model.buckets()[bucket].max_batch;
        let take = self.queues[bucket].len().min(max_batch);
        let jobs: Vec<Job> = self.queues[bucket].drain(..take).collect();
        self.metrics.queue_length.fetch_sub(jobs.len(), Ordering::Relaxed);
        let waves: Vec<&[f32]> = jobs.iter().map(|j| j.prepared.waveform.as_slice()).collect();
        let on_gpu = self.aligner.is_some() && jobs.iter().all(|j| GpuAligner::supports(&j.prepared.transcript));
        let ticket = self.model.submit(bucket, &waves, !on_gpu)?;
        self.in_flight.push_back(InFlight { ticket, jobs, started: Instant::now(), bucket, on_gpu });
        Ok(())
    }

    fn complete(&mut self, done: InFlight) -> Result<()> {
        let b = self.model.buckets()[done.bucket];
        let real: usize = done.jobs.iter().map(|j| j.prepared.waveform.len()).sum();
        let audio_seconds = real as f64 / f64::from(crate::acoustic_frontend::SAMPLE_RATE);
        let batch_size = done.jobs.len();
        let bucket_seconds = b.seconds();
        let queue_ms = |job: &Job| done.started.duration_since(job.enqueued).as_secs_f64() * MS_PER_SECOND;
        if done.on_gpu {
            let aligner = self.aligner.as_mut().context("GPU batch without an aligner")?;
            let transcripts: Vec<&NormalizedTranscript> = done.jobs.iter().map(|j| &j.prepared.transcript).collect();
            let started = Instant::now();
            let (alignments, gpu_ms) = self.model.wait_aligned(done.ticket, aligner, &transcripts, self.vocab.blank)?;
            // Per-request share of the batch's alignment time.
            let align_ms = started.elapsed().as_secs_f64() * MS_PER_SECOND / batch_size as f64;
            self.metrics.record_batch(batch_size, b.max_batch, real, b.max_samples, f64::from(gpu_ms), audio_seconds);
            for (job, alignment) in done.jobs.into_iter().zip(alignments) {
                let vocab = self.vocab.clone();
                let queue_ms = queue_ms(&job);
                let frames = num_frames(job.prepared.waveform.len());
                self.pool.spawn(move || {
                    let result = alignment
                        .map(|a| pipeline::to_result(&a, &job.prepared.transcript, &vocab, frames))
                        .map_err(RequestError::from);
                    let _ = job.reply.send(JobOutput {
                        result,
                        queue_ms,
                        encoder_gpu_ms: f64::from(gpu_ms),
                        align_ms,
                        batch_size,
                        bucket_seconds,
                    });
                });
            }
            return Ok(());
        }
        let output = self.model.wait(done.ticket)?;
        self.metrics.record_batch(
            batch_size,
            b.max_batch,
            real,
            b.max_samples,
            f64::from(output.gpu_ms),
            audio_seconds,
        );
        for (job, logits) in done.jobs.into_iter().zip(output.logits) {
            let vocab = self.vocab.clone();
            let queue_ms = queue_ms(&job);
            let gpu_ms = f64::from(output.gpu_ms);
            self.pool.spawn(move || {
                let started = Instant::now();
                let result = pipeline::finish(&logits, &job.prepared, &vocab);
                let align_ms = started.elapsed().as_secs_f64() * MS_PER_SECOND;
                let _ = job.reply.send(JobOutput {
                    result,
                    queue_ms,
                    encoder_gpu_ms: gpu_ms,
                    align_ms,
                    batch_size,
                    bucket_seconds,
                });
            });
        }
        Ok(())
    }
}
