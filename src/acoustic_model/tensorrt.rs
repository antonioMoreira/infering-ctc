//! TensorRT serving backend.
//!
//! - One execution context per optimization profile (= length bucket), all sharing one scratch allocation
//!   because they only ever run on the same compute stream.
//! - Two pipeline slots, each with its own device and pinned host buffers, so the upload of one batch and
//!   the download of another overlap with compute. Uploads, compute and downloads run on three streams
//!   ordered by events.
//! - Optionally one CUDA graph per (slot, bucket, batch size), captured on first use: input shapes are fixed
//!   per bucket, so a graph replays the whole engine launch sequence with one call.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context as _, Result, bail};
use tensorrt_sys::cuda::{DeviceBuffer, Event, Graph, PinnedBuffer, Stream};
use tensorrt_sys::{Context, Engine, IoMode, Runtime};

use super::{AcousticModel, INPUT_NAME, Logits, OUTPUT_NAME, num_frames, pad_batch};
use crate::forced_alignment::gpu::{GpuAligner, GpuItem, LOGITS_ROW_SLACK};
use crate::forced_alignment::{Alignment, AlignmentError};
use crate::model_compilation::engine::{Bucket, ENGINE_FILE, EngineManifest};
use crate::text_normalization::{NormalizedTranscript, TokenId};

/// Number of pipeline slots: two lets one batch transfer while the other computes.
pub const PIPELINE_SLOTS: usize = 2;

/// A batch handed to `TensorRtModel::submit`, waiting in a slot.
#[derive(Debug)]
struct Pending {
    bucket: usize,
    /// Unpadded length of each item.
    lengths: Vec<usize>,
    /// Whether the logits are being copied to the host (false: they stay on the device for GPU alignment).
    downloading: bool,
}

struct Slot {
    input: DeviceBuffer,
    output: DeviceBuffer,
    input_host: PinnedBuffer,
    output_host: PinnedBuffer,
    uploaded: Event,
    compute_start: Event,
    computed: Event,
    downloaded: Event,
    pending: Option<Pending>,
}

/// Handle to a submitted batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket(usize);

/// Output of one encoder pass.
#[derive(Debug)]
pub struct BatchOutput {
    pub logits: Vec<Logits>,
    /// GPU time of the encoder pass (compute stream only).
    pub gpu_ms: f32,
}

/// The TensorRT engine with everything needed to run it.
pub struct TensorRtModel {
    // Field order is drop order: graphs and contexts before the engine, the engine before the runtime.
    graphs: HashMap<(usize, usize, usize), Graph>,
    contexts: Vec<Context>,
    slots: Vec<Slot>,
    _scratch: DeviceBuffer,
    engine: Engine,
    _runtime: Runtime,
    upload: Stream,
    compute: Stream,
    download: Stream,
    pub manifest: EngineManifest,
    use_cuda_graphs: bool,
    next_slot: usize,
}

impl TensorRtModel {
    /// Loads `engine.plan` and `engine.json` from `dir`.
    pub fn load(dir: &Path, use_cuda_graphs: bool) -> Result<Self> {
        let manifest = EngineManifest::load(dir)?;
        let plan_path = dir.join(ENGINE_FILE);
        let plan = std::fs::read(&plan_path).with_context(|| format!("reading {}", plan_path.display()))?;
        let runtime = Runtime::new()?;
        let engine = runtime.deserialize(&plan)?;
        let io = engine.io_tensors();
        for (name, mode) in [(INPUT_NAME, IoMode::Input), (OUTPUT_NAME, IoMode::Output)] {
            if !io.iter().any(|(n, m)| n == name && *m == mode) {
                bail!("engine has no {mode:?} tensor {name:?}; it has {io:?}");
            }
            if engine.tensor_data_type(name)? != tensorrt_sys::DATA_TYPE_FLOAT {
                bail!("engine tensor {name:?} is not FP32");
            }
        }
        if engine.num_profiles() != manifest.buckets.len() {
            bail!("engine has {} profiles but its manifest {} buckets", engine.num_profiles(), manifest.buckets.len());
        }
        let scratch_bytes = engine.device_memory_size();
        let scratch = DeviceBuffer::new(scratch_bytes)?;
        let compute = Stream::new()?;
        let mut contexts = Vec::with_capacity(manifest.buckets.len());
        for (profile, bucket) in manifest.buckets.iter().enumerate() {
            let [_, _, max] = engine.profile_shape(INPUT_NAME, profile)?;
            if max != [bucket.max_batch as i64, bucket.max_samples as i64] {
                bail!("profile {profile} max shape {max:?} does not match bucket {bucket:?}");
            }
            let mut ctx = engine.create_context()?;
            // SAFETY: `scratch` is stored in `self` and dropped after the contexts.
            unsafe { ctx.set_device_memory(scratch.as_ptr(), scratch_bytes)? };
            ctx.set_profile(profile, &compute)?;
            contexts.push(ctx);
        }
        let input_floats = manifest.buckets.iter().map(|b| b.max_batch * b.max_samples).max().unwrap_or(0);
        // GPU alignment reads a few rows past the batch (see `LOGITS_ROW_SLACK`).
        let output_floats =
            manifest.buckets.iter().map(|b| b.max_batch * b.frames() * manifest.vocab_size).max().unwrap_or(0)
                + LOGITS_ROW_SLACK * manifest.vocab_size;
        let slots = (0..PIPELINE_SLOTS)
            .map(|_| -> Result<Slot> {
                Ok(Slot {
                    input: DeviceBuffer::new(input_floats * size_of::<f32>())?,
                    output: DeviceBuffer::new(output_floats * size_of::<f32>())?,
                    input_host: PinnedBuffer::new(input_floats * size_of::<f32>())?,
                    output_host: PinnedBuffer::new(output_floats * size_of::<f32>())?,
                    uploaded: Event::new()?,
                    compute_start: Event::new()?,
                    computed: Event::new()?,
                    downloaded: Event::new()?,
                    pending: None,
                })
            })
            .collect::<Result<_>>()?;
        compute.synchronize()?;
        tracing::info!(
            model = %manifest.model,
            precision = %manifest.precision,
            buckets = manifest.buckets.len(),
            scratch_mib = scratch_bytes >> 20,
            output_mib_per_slot = (output_floats * size_of::<f32>()) >> 20,
            "TensorRT engine loaded"
        );
        Ok(Self {
            graphs: HashMap::new(),
            contexts,
            slots,
            _scratch: scratch,
            engine,
            _runtime: runtime,
            upload: Stream::new()?,
            compute,
            download: Stream::new()?,
            manifest,
            use_cuda_graphs,
            next_slot: 0,
        })
    }

    pub fn buckets(&self) -> &[Bucket] {
        &self.manifest.buckets
    }

    /// Index of the smallest bucket that holds `samples`, if any.
    pub fn bucket_for(&self, samples: usize) -> Option<usize> {
        self.manifest.buckets.iter().position(|b| samples <= b.max_samples)
    }

    /// Whether a slot is free for `submit`.
    pub fn has_free_slot(&self) -> bool {
        self.slots[self.next_slot].pending.is_none()
    }

    /// Enqueues upload, encoder pass and (if `download_logits`) download of `batch` in `bucket` without
    /// waiting for them. Without the download, collect the batch with `wait_aligned`.
    pub fn submit(&mut self, bucket: usize, batch: &[&[f32]], download_logits: bool) -> Result<Ticket> {
        let b = self.manifest.buckets[bucket];
        if batch.is_empty() || batch.len() > b.max_batch {
            bail!("batch of {} does not fit bucket {bucket} (max {})", batch.len(), b.max_batch);
        }
        if let Some(w) = batch.iter().find(|w| w.len() > b.max_samples) {
            bail!("waveform of {} samples exceeds bucket {bucket} ({} samples)", w.len(), b.max_samples);
        }
        let index = self.next_slot;
        if self.slots[index].pending.is_some() {
            bail!("slot {index} is busy; wait for its ticket first");
        }
        self.next_slot = (self.next_slot + 1) % PIPELINE_SLOTS;

        let n = batch.len();
        let input_floats = n * b.max_samples;
        let output_floats = n * b.frames() * self.manifest.vocab_size;
        let slot = &mut self.slots[index];
        pad_batch(batch, b.max_samples, &mut slot.input_host.as_f32_mut()[..input_floats]);
        slot.input.copy_from_host(&slot.input_host, input_floats * size_of::<f32>(), &self.upload)?;
        slot.uploaded.record(&self.upload)?;
        self.compute.wait_event(&slot.uploaded)?;
        slot.compute_start.record(&self.compute)?;
        self.run_encoder(index, bucket, n)?;
        let slot = &mut self.slots[index];
        slot.computed.record(&self.compute)?;
        if download_logits {
            self.download.wait_event(&slot.computed)?;
            slot.output.copy_to_host(&mut slot.output_host, output_floats * size_of::<f32>(), &self.download)?;
            slot.downloaded.record(&self.download)?;
        }
        slot.pending =
            Some(Pending { bucket, lengths: batch.iter().map(|w| w.len()).collect(), downloading: download_logits });
        Ok(Ticket(index))
    }

    /// Enqueues the engine for slot `index` on the compute stream, through a CUDA graph if enabled.
    fn run_encoder(&mut self, index: usize, bucket: usize, n: usize) -> Result<()> {
        let key = (index, bucket, n);
        if let Some(graph) = self.graphs.get(&key) {
            return Ok(graph.launch(&self.compute)?);
        }
        let b = self.manifest.buckets[bucket];
        let ctx = &mut self.contexts[bucket];
        ctx.set_input_shape(INPUT_NAME, &[n as i64, b.max_samples as i64])?;
        let slot = &self.slots[index];
        // SAFETY: the slot buffers live as long as `self`, are large enough for the largest bucket, and the
        // caller waits for the ticket before reusing them.
        unsafe {
            ctx.set_tensor_address(INPUT_NAME, slot.input.as_ptr())?;
            ctx.set_tensor_address(OUTPUT_NAME, slot.output.as_ptr())?;
        }
        let shape = ctx.tensor_shape(OUTPUT_NAME)?;
        let expected = [n as i64, b.frames() as i64, self.manifest.vocab_size as i64];
        if shape != expected {
            bail!("engine output shape {shape:?}, expected {expected:?}");
        }
        // The first launch runs eagerly (TensorRT may allocate or tune lazily); later ones replay a graph.
        ctx.enqueue(&self.compute)?;
        if self.use_cuda_graphs {
            self.compute.synchronize()?;
            let graph = self.compute.capture(|s| ctx.enqueue(s))?;
            self.graphs.insert(key, graph);
        }
        Ok(())
    }

    /// Waits for a submitted batch and returns its logits, trimmed per item.
    pub fn wait(&mut self, ticket: Ticket) -> Result<BatchOutput> {
        let slot = &mut self.slots[ticket.0];
        let pending = slot.pending.take().context("ticket has no pending batch")?;
        if !pending.downloading {
            bail!("batch was submitted without a logits download; use wait_aligned");
        }
        slot.downloaded.synchronize()?;
        let gpu_ms = Event::elapsed_ms(&slot.compute_start, &slot.computed)?;
        let b = self.manifest.buckets[pending.bucket];
        let vocab = self.manifest.vocab_size;
        let host = slot.output_host.as_f32();
        let logits = pending
            .lengths
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                let frames = num_frames(len).min(b.frames());
                let start = i * b.frames() * vocab;
                Logits { num_frames: frames, vocab_size: vocab, data: host[start..start + frames * vocab].to_vec() }
            })
            .collect();
        Ok(BatchOutput { logits, gpu_ms })
    }

    /// Aligns a batch submitted without a logits download on the GPU, reading its logits in place on the
    /// compute stream. `items[i]` is the transcript of the batch's `i`-th waveform.
    pub fn wait_aligned(
        &mut self,
        ticket: Ticket,
        aligner: &mut GpuAligner,
        transcripts: &[&NormalizedTranscript],
        blank: TokenId,
    ) -> Result<(Vec<Result<Alignment, AlignmentError>>, f32)> {
        let slot = &mut self.slots[ticket.0];
        let pending = slot.pending.take().context("ticket has no pending batch")?;
        if transcripts.len() != pending.lengths.len() {
            bail!("{} transcripts for a batch of {}", transcripts.len(), pending.lengths.len());
        }
        let b = self.manifest.buckets[pending.bucket];
        let items: Vec<GpuItem<'_>> = transcripts
            .iter()
            .zip(&pending.lengths)
            .map(|(t, &len)| GpuItem { transcript: t, num_frames: num_frames(len).min(b.frames()) })
            .collect();
        let results =
            aligner.align(&self.compute, slot.output.as_ptr(), b.frames(), self.manifest.vocab_size, &items, blank)?;
        let gpu_ms = Event::elapsed_ms(&slot.compute_start, &slot.computed)?;
        Ok((results, gpu_ms))
    }

    /// Compiles the GPU alignment kernels against this engine's logits buffer (see `GpuAligner::warm_up`).
    pub fn warm_up_aligner(
        &mut self,
        aligner: &mut GpuAligner,
        vocab_tokens: &[TokenId],
        blank: TokenId,
    ) -> Result<()> {
        let frames = self.manifest.buckets[0].frames();
        aligner.warm_up(
            &self.compute,
            self.slots[0].output.as_ptr(),
            frames,
            self.manifest.vocab_size,
            vocab_tokens,
            blank,
        )
    }

    /// Waits for all work queued on the compute stream (encoder passes and GPU alignment).
    pub fn synchronize_compute(&self) -> Result<()> {
        Ok(self.compute.synchronize()?)
    }

    /// Engine scratch memory in bytes.
    pub fn scratch_bytes(&self) -> usize {
        self.engine.device_memory_size()
    }
}

impl AcousticModel for TensorRtModel {
    fn vocab_size(&self) -> usize {
        self.manifest.vocab_size
    }

    /// Runs `batch` in the smallest bucket that holds its longest item, in chunks of the bucket's batch size.
    fn infer(&mut self, batch: &[&[f32]]) -> Result<Vec<Logits>> {
        let longest = batch.iter().map(|w| w.len()).max().unwrap_or(0);
        let bucket = self.bucket_for(longest).with_context(|| format!("no bucket holds {longest} samples"))?;
        let mut out = Vec::with_capacity(batch.len());
        for chunk in batch.chunks(self.manifest.buckets[bucket].max_batch) {
            let ticket = self.submit(bucket, chunk, true)?;
            out.extend(self.wait(ticket)?.logits);
        }
        Ok(out)
    }
}
