//! Audio front end: decode WAV, mix to mono, resample to 16 kHz and normalize the waveform the way the
//! omniASR models expect it (zero mean, unit variance over the whole segment).

use std::path::Path;

use anyhow::{Context, Result, bail};
use rubato::{FftFixedIn, Resampler};

/// Sample rate the CTC models take, in Hz.
pub const SAMPLE_RATE: u32 = 16_000;

/// Scale between 16-bit PCM and `f32` samples: `|i16::MIN|` (32768), so `i16::MIN` maps to exactly -1.0.
/// `i16::MIN.abs()` would overflow `i16`.
pub const I16_FULL_SCALE: f32 = i16::MIN.unsigned_abs() as f32;

/// Added to the waveform variance before the square root, as in sherpa-onnx's omniASR front end
/// (`NormalizeFeatures`), so silence does not divide by zero.
pub const NORMALIZATION_EPSILON: f32 = 1e-5;

/// Input chunk size of the FFT resampler, in frames. A power of two keeps the FFT fast; 1024 frames is
/// 64 ms at 16 kHz, small enough that the final partial chunk wastes little work.
const RESAMPLER_CHUNK_FRAMES: usize = 1024;

/// Number of sub-chunks the FFT resampler splits each chunk into; 2 halves its latency at little cost.
const RESAMPLER_SUB_CHUNKS: usize = 2;

/// Mono audio at `SAMPLE_RATE`, samples in [-1, 1].
#[derive(Debug, Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
}

impl Audio {
    pub fn duration_seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(SAMPLE_RATE)
    }
}

/// Reads a PCM or float WAV file and converts it to mono 16 kHz.
pub fn read_wav(path: &Path) -> Result<Audio> {
    let reader = hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            // Scale any integer bit depth to [-1, 1]: full scale is 2^(bits - 1).
            let full_scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader.into_samples::<i32>().map(|s| s.map(|v| v as f32 / full_scale)).collect::<Result<_, _>>()?
        }
        hound::SampleFormat::Float => reader.into_samples::<f32>().collect::<Result<_, _>>()?,
    };
    let mono = downmix(&interleaved, channels);
    Ok(Audio { samples: resample(&mono, spec.sample_rate)? })
}

/// Converts little-endian 16-bit PCM bytes (mono) to samples in [-1, 1].
pub fn pcm_s16le_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(size_of::<i16>()) {
        bail!("PCM payload has an odd number of bytes ({})", bytes.len());
    }
    Ok(bytes
        .as_chunks::<{ size_of::<i16>() }>()
        .0
        .iter()
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / I16_FULL_SCALE)
        .collect())
}

/// Averages interleaved channels into one.
pub fn downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32).collect()
}

/// Resamples mono audio from `rate` to `SAMPLE_RATE`.
pub fn resample(samples: &[f32], rate: u32) -> Result<Vec<f32>> {
    if rate == SAMPLE_RATE || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let mut resampler =
        FftFixedIn::<f32>::new(rate as usize, SAMPLE_RATE as usize, RESAMPLER_CHUNK_FRAMES, RESAMPLER_SUB_CHUNKS, 1)?;
    let expected = (samples.len() as u64 * u64::from(SAMPLE_RATE)).div_ceil(u64::from(rate)) as usize;
    let delay = resampler.output_delay();
    let mut out = Vec::with_capacity(expected + delay);
    let mut pos = 0;
    while pos < samples.len() {
        let needed = resampler.input_frames_next();
        let end = (pos + needed).min(samples.len());
        let chunk = &samples[pos..end];
        let frames = if chunk.len() == needed {
            resampler.process(&[chunk], None)?
        } else {
            resampler.process_partial(Some(&[chunk]), None)?
        };
        out.extend_from_slice(&frames[0]);
        pos = end;
    }
    // Flush the resampler's delay line.
    while out.len() < expected + delay {
        let frames = resampler.process_partial::<&[f32]>(None, None)?;
        if frames[0].is_empty() {
            break;
        }
        out.extend_from_slice(&frames[0]);
    }
    Ok(out.into_iter().skip(delay).take(expected).collect())
}

/// Zero mean, unit variance over the whole segment, in place.
pub fn normalize_waveform(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let n = samples.len() as f64;
    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    // Variance from centered values: E[x^2] - E[x]^2 cancels badly near constant signals.
    let var = samples.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n;
    let inv_std = 1.0 / (var + f64::from(NORMALIZATION_EPSILON)).sqrt();
    for x in samples.iter_mut() {
        *x = ((f64::from(*x) - mean) * inv_std) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i16_scale_maps_min_to_minus_one() {
        assert_eq!(f32::from(i16::MIN) / I16_FULL_SCALE, -1.0);
    }

    #[test]
    fn normalization_gives_zero_mean_unit_variance() {
        let mut x: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.1).sin() * 0.3 + 0.2).collect();
        normalize_waveform(&mut x);
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32;
        assert!(mean.abs() < 1e-4);
        assert!((var - 1.0).abs() < 1e-3);
    }

    #[test]
    fn resampling_keeps_duration() {
        let rate = 24_000;
        let x: Vec<f32> = (0..rate).map(|i| (i as f32 * 0.01).sin()).collect();
        let y = resample(&x, rate as u32).unwrap();
        assert_eq!(y.len(), SAMPLE_RATE as usize);
    }

    #[test]
    fn pcm_bytes_decode() {
        let bytes = [0x00, 0x80, 0xff, 0x7f];
        let s = pcm_s16le_to_f32(&bytes).unwrap();
        assert_eq!(s[0], -1.0);
        assert!((s[1] - 32767.0 / 32768.0).abs() < 1e-7);
    }
}
