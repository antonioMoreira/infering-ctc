//! Server metrics: request latency (p50/p99), batch occupancy, padding ratio, queue length and GPU time
//! per audio second, exposed in Prometheus text format.

use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use hdrhistogram::Histogram;

/// Microseconds per millisecond.
const US_PER_MS: f64 = 1000.0;

/// Highest latency the histogram tracks: 60 s in microseconds, far beyond any healthy request.
const MAX_LATENCY_US: u64 = 60_000_000;

/// Significant decimal digits kept by the latency histogram (3 gives 0.1% resolution).
const HISTOGRAM_PRECISION: u8 = 3;

/// Latency quantiles exported.
const QUANTILES: [f64; 3] = [0.5, 0.9, 0.99];

#[derive(Default)]
struct BatchTotals {
    batches: u64,
    items: u64,
    /// Sum over batches of items / max_batch.
    occupancy: f64,
    real_samples: u64,
    padded_samples: u64,
    gpu_ms: f64,
    audio_seconds: f64,
}

/// Shared metrics registry.
pub struct Metrics {
    latency_us: Mutex<Histogram<u64>>,
    queue_us: Mutex<Histogram<u64>>,
    batches: Mutex<BatchTotals>,
    pub queue_length: AtomicUsize,
    pub requests_ok: AtomicU64,
    pub requests_rejected: AtomicU64,
    pub requests_failed: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        let hist = || Histogram::new_with_max(MAX_LATENCY_US, HISTOGRAM_PRECISION).expect("valid histogram bounds");
        Self {
            latency_us: Mutex::new(hist()),
            queue_us: Mutex::new(hist()),
            batches: Mutex::new(BatchTotals::default()),
            queue_length: AtomicUsize::new(0),
            requests_ok: AtomicU64::new(0),
            requests_rejected: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
        }
    }
}

impl Metrics {
    pub fn record_latency(&self, total_ms: f64, queue_ms: f64) {
        let to_us = |ms: f64| ((ms * US_PER_MS) as u64).min(MAX_LATENCY_US);
        if let Ok(mut h) = self.latency_us.lock() {
            h.saturating_record(to_us(total_ms));
        }
        if let Ok(mut h) = self.queue_us.lock() {
            h.saturating_record(to_us(queue_ms));
        }
    }

    /// Records one encoder pass.
    pub fn record_batch(
        &self,
        items: usize,
        max_batch: usize,
        real_samples: usize,
        bucket_samples: usize,
        gpu_ms: f64,
        audio_seconds: f64,
    ) {
        if let Ok(mut b) = self.batches.lock() {
            b.batches += 1;
            b.items += items as u64;
            b.occupancy += items as f64 / max_batch as f64;
            b.real_samples += real_samples as u64;
            b.padded_samples += (items * bucket_samples - real_samples) as u64;
            b.gpu_ms += gpu_ms;
            b.audio_seconds += audio_seconds;
        }
    }

    /// Prometheus text exposition.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let quantiles = |out: &mut String, name: &str, help: &str, h: &Mutex<Histogram<u64>>| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} summary");
            if let Ok(h) = h.lock() {
                for q in QUANTILES {
                    let _ = writeln!(out, "{name}{{quantile=\"{q}\"}} {}", h.value_at_quantile(q) as f64 / US_PER_MS);
                }
                let _ = writeln!(out, "{name}_count {}", h.len());
            }
        };
        quantiles(
            &mut out,
            "ctc_request_latency_ms",
            "Time from request arrival to response, in ms.",
            &self.latency_us,
        );
        quantiles(
            &mut out,
            "ctc_queue_wait_ms",
            "Time a request waited before its encoder pass, in ms.",
            &self.queue_us,
        );
        let counter = |out: &mut String, name: &str, help: &str, v: u64| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}");
        };
        let gauge = |out: &mut String, name: &str, help: &str, v: f64| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {v}");
        };
        counter(&mut out, "ctc_requests_ok_total", "Requests answered.", self.requests_ok.load(Ordering::Relaxed));
        counter(
            &mut out,
            "ctc_requests_rejected_total",
            "Requests rejected (queue full or invalid).",
            self.requests_rejected.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ctc_requests_failed_total",
            "Requests that failed (alignment impossible or internal error).",
            self.requests_failed.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "ctc_queue_length",
            "Requests waiting for an encoder pass.",
            self.queue_length.load(Ordering::Relaxed) as f64,
        );
        if let Ok(b) = self.batches.lock() {
            let n = b.batches.max(1) as f64;
            counter(&mut out, "ctc_batches_total", "Encoder passes.", b.batches);
            gauge(&mut out, "ctc_batch_size_mean", "Mean items per encoder pass.", b.items as f64 / n);
            gauge(
                &mut out,
                "ctc_batch_occupancy_mean",
                "Mean items per pass over the bucket's batch size.",
                b.occupancy / n,
            );
            let total = (b.real_samples + b.padded_samples).max(1) as f64;
            gauge(
                &mut out,
                "ctc_padding_ratio",
                "Padded samples over all samples sent to the encoder.",
                b.padded_samples as f64 / total,
            );
            gauge(
                &mut out,
                "ctc_encoder_gpu_ms_per_audio_second",
                "Encoder GPU time per second of audio.",
                b.gpu_ms / b.audio_seconds.max(f64::MIN_POSITIVE),
            );
            gauge(&mut out, "ctc_audio_seconds_total", "Seconds of audio aligned.", b.audio_seconds);
        }
        out
    }
}
