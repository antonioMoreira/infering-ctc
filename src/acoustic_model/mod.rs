//! The acoustic model: normalized 16 kHz waveform in, per-frame CTC logits out.
//!
//! Two backends implement [`AcousticModel`]: [`onnx_runtime`] (CPU reference, ONNX Runtime) and
//! [`tensorrt`] (the serving engine).

pub mod onnx_runtime;
pub mod tensorrt;

use anyhow::Result;

use crate::acoustic_frontend::SAMPLE_RATE;

/// Hop between output frames in input samples: the wav2vec2 convolutional feature encoder has strides
/// (5, 2, 2, 2, 2, 2, 2), whose product is 320 samples (20 ms at 16 kHz).
pub const FRAME_STRIDE_SAMPLES: usize = 320;

/// Receptive field of the convolutional feature encoder in samples (kernels 10, 3, 3, 3, 3, 2, 2 with the
/// strides above): the shortest input that gives one frame. sherpa-onnx rejects shorter input for the same
/// reason (`kOmnilingualMinNumSamples`).
pub const RECEPTIVE_FIELD_SAMPLES: usize = 400;

/// Duration of one output frame in seconds.
pub const FRAME_SECONDS: f64 = FRAME_STRIDE_SAMPLES as f64 / SAMPLE_RATE as f64;

/// Longest audio segment the omniASR models accept, in seconds.
pub const MAX_AUDIO_SECONDS: usize = 40;

/// Longest audio segment in samples.
pub const MAX_AUDIO_SAMPLES: usize = MAX_AUDIO_SECONDS * SAMPLE_RATE as usize;

/// Name of the model's waveform input in the sherpa-onnx export.
pub const INPUT_NAME: &str = "x";

/// Name of the model's logits output in the sherpa-onnx export.
pub const OUTPUT_NAME: &str = "logits";

/// Number of output frames for `samples` input samples (0 if shorter than the receptive field).
pub fn num_frames(samples: usize) -> usize {
    if samples < RECEPTIVE_FIELD_SAMPLES { 0 } else { (samples - RECEPTIVE_FIELD_SAMPLES) / FRAME_STRIDE_SAMPLES + 1 }
}

/// Per-frame CTC logits of one segment, row-major `[num_frames, vocab_size]`.
#[derive(Debug, Clone)]
pub struct Logits {
    pub num_frames: usize,
    pub vocab_size: usize,
    pub data: Vec<f32>,
}

impl Logits {
    pub fn frame(&self, t: usize) -> &[f32] {
        &self.data[t * self.vocab_size..(t + 1) * self.vocab_size]
    }
}

/// A backend that runs the acoustic model on a batch of normalized waveforms.
pub trait AcousticModel {
    /// Output vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Runs one batch. Each waveform is zero-padded to the longest in the batch (or the backend's bucket
    /// length); each result is trimmed to the frames of its own unpadded length.
    fn infer(&mut self, batch: &[&[f32]]) -> Result<Vec<Logits>>;
}

/// Copies `batch` into a zero-padded row-major `[batch.len(), padded_len]` buffer.
pub fn pad_batch(batch: &[&[f32]], padded_len: usize, out: &mut [f32]) {
    for (row, wave) in out.chunks_exact_mut(padded_len).zip(batch) {
        row[..wave.len()].copy_from_slice(wave);
        row[wave.len()..].fill(0.0);
    }
}

/// Splits a `[batch, frames, vocab]` output into per-item logits trimmed to each item's own frame count.
pub fn split_logits(output: &[f32], batch: &[&[f32]], padded_frames: usize, vocab_size: usize) -> Vec<Logits> {
    batch
        .iter()
        .enumerate()
        .map(|(i, wave)| {
            let frames = num_frames(wave.len()).min(padded_frames);
            let start = i * padded_frames * vocab_size;
            Logits { num_frames: frames, vocab_size, data: output[start..start + frames * vocab_size].to_vec() }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_matches_conv_stack() {
        assert_eq!(num_frames(RECEPTIVE_FIELD_SAMPLES - 1), 0);
        assert_eq!(num_frames(RECEPTIVE_FIELD_SAMPLES), 1);
        assert_eq!(num_frames(SAMPLE_RATE as usize), 49);
        assert_eq!(num_frames(MAX_AUDIO_SAMPLES), 1999);
    }

    #[test]
    fn frame_is_twenty_ms() {
        assert!((FRAME_SECONDS - 0.02).abs() < 1e-12);
    }
}
