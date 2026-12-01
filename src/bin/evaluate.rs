//! Evaluation tools: check the ONNX Runtime reference on the export's test audio, score a backend on the
//! evaluation set (word-boundary error and CER), compare two backends' alignments, and print the evaluation
//! set's duration distribution. The load generator is in `load`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use infering_ctc::acoustic_frontend::{SAMPLE_RATE, normalize_waveform, read_wav};
use infering_ctc::acoustic_model::onnx_runtime::OnnxRuntimeModel;
use infering_ctc::acoustic_model::tensorrt::TensorRtModel;
use infering_ctc::acoustic_model::{AcousticModel, FRAME_SECONDS, Logits, num_frames};
use infering_ctc::evaluation::{self, BoundaryErrors, DEFAULT_EVAL_DIR, HypWord, MS_PER_SECOND, PERCENT};
use infering_ctc::forced_alignment::gpu::GpuAligner;
use infering_ctc::forced_alignment::greedy_decode;
use infering_ctc::model_compilation::engine::DEFAULT_BUCKET_SECONDS;
use infering_ctc::model_compilation::manifest::{DEFAULT_MODELS_DIR, ModelId, TEST_WAV_TRANSCRIPTS, TEST_WAVS_DIR};
use infering_ctc::serving::load as load_support;
use infering_ctc::serving::pipeline::{self, AlignmentResult};
use infering_ctc::text_normalization::Vocabulary;
use serde::{Deserialize, Serialize};

/// Default directory for evaluation results.
const DEFAULT_RESULTS_DIR: &str = "results";

#[derive(Parser)]
#[command(about)]
struct Cli {
    #[arg(long, default_value = DEFAULT_MODELS_DIR)]
    models_dir: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
enum Backend {
    /// ONNX Runtime on the CPU (reference).
    Ort,
    /// A TensorRT engine.
    Trt,
}

#[derive(Subcommand)]
enum Command {
    /// Greedy CTC text of the export's test audio with ONNX Runtime.
    Reference {
        #[arg(long, default_value = "omniasr-ctc-300m")]
        model: ModelId,
        #[arg(long, default_value_t = default_threads())]
        threads: usize,
    },
    /// Score a backend on the evaluation set and write per-clip alignments.
    Score {
        #[arg(long, default_value = "omniasr-ctc-300m")]
        model: ModelId,
        #[arg(long, value_enum, default_value = "ort")]
        backend: Backend,
        /// Engine directory (TensorRT backend).
        #[arg(long)]
        engine: Option<PathBuf>,
        /// Run TensorRT with CUDA graphs.
        #[arg(long)]
        cuda_graphs: bool,
        #[arg(long, default_value = DEFAULT_EVAL_DIR)]
        eval_dir: PathBuf,
        #[arg(long)]
        lang: Option<String>,
        /// Output file; default `results/<model>-<backend>.json`.
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = default_threads())]
        threads: usize,
        /// Batch this many clips per encoder call (TensorRT backend), to exercise padding.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Zero-pad each waveform to its default bucket length before the encoder, as the TensorRT engine
        /// does (to separate padding effects from precision effects).
        #[arg(long)]
        pad_to_bucket: bool,
    },
    /// Reprint the scores of a `score` output file against the evaluation set.
    Report {
        file: PathBuf,
        #[arg(long, default_value = DEFAULT_EVAL_DIR)]
        eval_dir: PathBuf,
        /// Move every word start earlier by this many ms (calibration experiment).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        start_offset_ms: f64,
        /// Move every word end later by this many ms (calibration experiment).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        end_offset_ms: f64,
    },
    /// Align the evaluation set with the TensorRT engine twice, on the CPU and with the cuTile kernels, and
    /// compare the two alignments (same logits).
    GpuCheck {
        #[arg(long)]
        engine: PathBuf,
        #[arg(long, default_value = DEFAULT_EVAL_DIR)]
        eval_dir: PathBuf,
        /// Clips per encoder batch (capped by the bucket's batch size).
        #[arg(long, default_value_t = 4)]
        batch: usize,
    },
    /// Compare two score outputs: word boundary differences in frames and greedy text equality.
    Diff { a: PathBuf, b: PathBuf },
    /// Duration distribution of the evaluation set.
    Durations {
        #[arg(long, default_value = DEFAULT_EVAL_DIR)]
        eval_dir: PathBuf,
    },
    /// Load generator against a running server.
    Load(load_support::LoadArgs),
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Per-clip output of `score`.
#[derive(Debug, Serialize, Deserialize)]
struct ClipResult {
    lang: String,
    id: String,
    duration_s: f64,
    greedy_text: String,
    normalized_reference: String,
    char_edits: usize,
    reference_chars: usize,
    alignment: Option<AlignmentResult>,
    error: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ScoreFile {
    model: ModelId,
    backend: String,
    clips: Vec<ClipResult>,
}

fn load_model(
    model: ModelId,
    models_dir: &Path,
    backend: Backend,
    engine: Option<&Path>,
    cuda_graphs: bool,
    threads: usize,
    vocab: &Vocabulary,
) -> Result<Box<dyn AcousticModel>> {
    Ok(match backend {
        Backend::Ort => Box::new(OnnxRuntimeModel::load(&model.onnx_path(models_dir), threads, vocab.len())?),
        Backend::Trt => {
            let dir = engine.context("--engine is required for the TensorRT backend")?;
            let m = TensorRtModel::load(dir, cuda_graphs)?;
            if m.manifest.model != model {
                bail!("engine was built for {}, not {model}", m.manifest.model);
            }
            Box::new(m)
        }
    })
}

/// Pads each waveform to the smallest default bucket that holds it, then trims the logits back.
struct PaddedToBucket(Box<dyn AcousticModel>);

impl AcousticModel for PaddedToBucket {
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn infer(&mut self, batch: &[&[f32]]) -> Result<Vec<Logits>> {
        let mut out = Vec::with_capacity(batch.len());
        for wave in batch {
            let bucket = DEFAULT_BUCKET_SECONDS
                .iter()
                .map(|s| (s * f64::from(SAMPLE_RATE)).round() as usize)
                .find(|&n| n >= wave.len())
                .unwrap_or(wave.len());
            let mut padded = wave.to_vec();
            padded.resize(bucket, 0.0);
            let mut logits = self.0.infer(&[&padded])?.remove(0);
            logits.num_frames = num_frames(wave.len());
            logits.data.truncate(logits.num_frames * logits.vocab_size);
            out.push(logits);
        }
        Ok(out)
    }
}

fn reference(model: ModelId, models_dir: &Path, threads: usize) -> Result<()> {
    let vocab = Vocabulary::load(&model.tokens_path(models_dir))?;
    let onnx = model.onnx_path(models_dir);
    let mut ort = OnnxRuntimeModel::load(&onnx, threads, vocab.len())?;
    print!("{}", ort.describe());
    let dir = model.dir(models_dir).join(TEST_WAVS_DIR);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)?.map(|e| e.map(|e| e.path())).collect::<Result<_, _>>()?;
    paths.sort();
    for path in paths {
        let mut audio = read_wav(&path)?;
        normalize_waveform(&mut audio.samples);
        let started = Instant::now();
        let logits = ort.infer(&[&audio.samples])?.remove(0);
        let elapsed = started.elapsed().as_secs_f64();
        let text = vocab.decode(&greedy_decode(&logits, vocab.blank));
        let duration = audio.samples.len() as f64 / f64::from(SAMPLE_RATE);
        println!(
            "{}: {:.2} s audio, {} frames, {:.2} s CPU (RTF {:.3})\n  {text}",
            path.file_name().unwrap_or_default().to_string_lossy(),
            duration,
            logits.num_frames,
            elapsed,
            elapsed / duration
        );
        let rel = format!("{TEST_WAVS_DIR}/{}", path.file_name().unwrap_or_default().to_string_lossy());
        if let Some((_, expected)) = TEST_WAV_TRANSCRIPTS.iter().find(|(p, _)| *p == rel) {
            let (edits, len) = evaluation::char_errors(&text, expected);
            println!("  expected: {expected}\n  CER {:.3}", edits as f64 / len as f64);
            if edits > 0 {
                bail!("greedy output of {rel} differs from the documented transcript");
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn score(
    model: ModelId,
    models_dir: &Path,
    backend: Backend,
    engine: Option<&Path>,
    cuda_graphs: bool,
    eval_dir: &Path,
    lang: Option<&str>,
    out: Option<PathBuf>,
    threads: usize,
    batch: usize,
    pad_to_bucket: bool,
) -> Result<()> {
    let vocab = Vocabulary::load(&model.tokens_path(models_dir))?;
    let mut am = load_model(model, models_dir, backend, engine, cuda_graphs, threads, &vocab)?;
    if pad_to_bucket {
        am = Box::new(PaddedToBucket(am));
    }
    let clips = evaluation::load_clips(eval_dir, lang)?;
    if clips.is_empty() {
        bail!("no clips in {}", eval_dir.display());
    }
    let mut results = Vec::new();
    let started = Instant::now();
    let mut audio_seconds = 0.0;
    for group in clips.chunks(batch.max(1)) {
        let mut prepared = Vec::new();
        for clip in group {
            let audio = read_wav(&clip.wav)?;
            audio_seconds += audio.duration_seconds();
            prepared.push((clip, audio.duration_seconds(), pipeline::prepare(audio.samples, &clip.transcript, &vocab)));
        }
        let ok: Vec<&[f32]> =
            prepared.iter().filter_map(|(_, _, p)| p.as_ref().ok().map(|p| p.waveform.as_slice())).collect();
        let mut logits = am.infer(&ok)?.into_iter();
        for (clip, duration_s, prep) in prepared {
            let normalized_reference = prep.as_ref().map(|p| p.transcript.text(&vocab)).unwrap_or_default();
            let mut r = ClipResult {
                lang: clip.lang.clone(),
                id: clip.id.clone(),
                duration_s,
                greedy_text: String::new(),
                normalized_reference,
                char_edits: 0,
                reference_chars: 0,
                alignment: None,
                error: None,
            };
            match prep {
                Err(e) => r.error = Some(e.to_string()),
                Ok(p) => {
                    let l = logits.next().context("missing logits")?;
                    r.greedy_text = vocab.decode(&greedy_decode(&l, vocab.blank));
                    (r.char_edits, r.reference_chars) =
                        evaluation::char_errors(&r.greedy_text, &r.normalized_reference);
                    match pipeline::finish(&l, &p, &vocab) {
                        Ok(a) => r.alignment = Some(a),
                        Err(e) => r.error = Some(e.to_string()),
                    }
                }
            }
            results.push(r);
        }
        eprint!(".");
    }
    eprintln!();
    let elapsed = started.elapsed().as_secs_f64();
    report(&clips, &results)?;
    println!(
        "{} clips, {audio_seconds:.1} s audio in {elapsed:.1} s ({:.1}x real time)",
        results.len(),
        audio_seconds / elapsed
    );
    let backend_name = match (backend, engine) {
        (Backend::Ort, _) => "ort".to_string(),
        (Backend::Trt, Some(dir)) => {
            format!("trt-{}", dir.file_name().unwrap_or_default().to_string_lossy())
        }
        (Backend::Trt, None) => "trt".to_string(),
    };
    let out = out.unwrap_or_else(|| PathBuf::from(DEFAULT_RESULTS_DIR).join(format!("{model}-{backend_name}.json")));
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out, serde_json::to_string(&ScoreFile { model, backend: backend_name, clips: results })?)?;
    println!("written to {}", out.display());
    Ok(())
}

fn hyp_words(a: &AlignmentResult) -> Vec<HypWord> {
    a.words.iter().filter_map(|w| Some(HypWord { text: w.text.clone(), start: w.start?, end: w.end? })).collect()
}

/// Prints per-language and overall word-boundary error and CER.
fn report(clips: &[evaluation::Clip], results: &[ClipResult]) -> Result<()> {
    let mut by_lang: BTreeMap<String, (BoundaryErrors, usize, usize, usize)> = BTreeMap::new();
    for (clip, r) in clips.iter().zip(results) {
        let entry = by_lang.entry(r.lang.clone()).or_default();
        entry.1 += r.char_edits;
        entry.2 += r.reference_chars;
        match &r.alignment {
            Some(a) => entry.0.extend(&evaluation::boundary_errors(&hyp_words(a), &clip.reference)),
            None => entry.3 += 1,
        }
    }
    let mut total = BoundaryErrors::default();
    let (mut edits, mut chars, mut failed) = (0, 0, 0);
    println!(
        "lang  words matched  mean_ms  median_ms  p90_ms  <=20ms  <=50ms  <=100ms   CER  failed  start_bias_ms  end_bias_ms"
    );
    let print_row = |name: &str, e: &BoundaryErrors, ed: usize, ch: usize, f: usize| {
        let s = evaluation::error_stats(&e.all());
        let within: Vec<String> = s.within.iter().map(|(_, share)| format!("{:6.1}%", share * PERCENT)).collect();
        let (start_bias, end_bias) = e.bias();
        println!(
            "{name:<5} {:>5} {:>7} {:>8.1} {:>10.1} {:>7.1} {} {:5.3} {:>7} {:>14.1} {:>12.1}",
            e.reference_words,
            e.reference_words - e.unmatched,
            s.mean_ms,
            s.median_ms,
            s.p90_ms,
            within.join(" "),
            ed as f64 / ch.max(1) as f64,
            f,
            start_bias * MS_PER_SECOND,
            end_bias * MS_PER_SECOND
        );
    };
    for (lang, (e, ed, ch, f)) in &by_lang {
        print_row(lang, e, *ed, *ch, *f);
        total.extend(e);
        edits += ed;
        chars += ch;
        failed += f;
    }
    print_row("all", &total, edits, chars, failed);
    Ok(())
}

fn diff(a: &Path, b: &Path) -> Result<()> {
    let read = |p: &Path| -> Result<ScoreFile> { Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?) };
    let (fa, fb) = (read(a)?, read(b)?);
    let index: BTreeMap<(String, String), &ClipResult> =
        fb.clips.iter().map(|c| ((c.lang.clone(), c.id.clone()), c)).collect();
    // Histogram of absolute boundary differences in frames.
    let mut hist: BTreeMap<i64, usize> = BTreeMap::new();
    let (mut same_text, mut clips, mut boundaries) = (0, 0, 0);
    let mut worst: Vec<(i64, String)> = Vec::new();
    for ca in &fa.clips {
        let Some(cb) = index.get(&(ca.lang.clone(), ca.id.clone())) else { continue };
        clips += 1;
        same_text += usize::from(ca.greedy_text == cb.greedy_text);
        let (Some(xa), Some(xb)) = (&ca.alignment, &cb.alignment) else { continue };
        let mut clip_max = 0;
        for (wa, wb) in xa.words.iter().zip(&xb.words) {
            for (ta, tb) in [(wa.start, wb.start), (wa.end, wb.end)] {
                if let (Some(ta), Some(tb)) = (ta, tb) {
                    let frames = ((ta - tb).abs() / FRAME_SECONDS).round() as i64;
                    *hist.entry(frames).or_default() += 1;
                    boundaries += 1;
                    clip_max = clip_max.max(frames);
                }
            }
        }
        worst.push((clip_max, format!("{}/{}", ca.lang, ca.id)));
    }
    println!("{} vs {}: {clips} common clips, identical greedy text in {same_text}", fa.backend, fb.backend);
    println!("boundary difference (frames of {:.0} ms): count", FRAME_SECONDS * MS_PER_SECOND);
    for (frames, n) in &hist {
        println!("  {frames:>3}: {n:>6} ({:.2}%)", *n as f64 * PERCENT / boundaries.max(1) as f64);
    }
    worst.sort();
    let within_one = hist.iter().filter(|(f, _)| **f <= 1).map(|(_, n)| n).sum::<usize>();
    println!("within one frame: {:.3}%", within_one as f64 * PERCENT / boundaries.max(1) as f64);
    println!("worst clips: {:?}", worst.iter().rev().take(5).collect::<Vec<_>>());
    Ok(())
}

fn gpu_check(models_dir: &Path, engine: &Path, eval_dir: &Path, batch: usize) -> Result<()> {
    let mut model = TensorRtModel::load(engine, false)?;
    let vocab = Vocabulary::load(&model.manifest.model.tokens_path(models_dir))?;
    let mut aligner = GpuAligner::new()?;
    let clips = evaluation::load_clips(eval_dir, None)?;
    let mut prepared = Vec::new();
    for clip in &clips {
        prepared.push(pipeline::prepare(read_wav(&clip.wav)?.samples, &clip.transcript, &vocab)?);
    }
    // Group by bucket so every batch is one encoder pass.
    let mut by_bucket: BTreeMap<usize, Vec<&pipeline::Prepared>> = BTreeMap::new();
    for p in &prepared {
        let bucket = model.bucket_for(p.waveform.len()).context("no bucket")?;
        by_bucket.entry(bucket).or_default().push(p);
    }
    let (mut items, mut identical_paths, mut boundaries, mut max_score_diff) = (0usize, 0usize, 0usize, 0f32);
    let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
    let (mut cpu_s, mut gpu_s) = (0.0, 0.0);
    let mut warmed = false;
    for (bucket, group) in by_bucket {
        let size = batch.min(model.buckets()[bucket].max_batch).max(1);
        for chunk in group.chunks(size) {
            let waves: Vec<&[f32]> = chunk.iter().map(|p| p.waveform.as_slice()).collect();
            let ticket = model.submit(bucket, &waves, true)?;
            let logits = model.wait(ticket)?.logits;
            let started = Instant::now();
            let cpu: Vec<_> = chunk
                .iter()
                .zip(&logits)
                .map(|(p, l)| infering_ctc::forced_alignment::align(l, &p.transcript, vocab.blank))
                .collect();
            cpu_s += started.elapsed().as_secs_f64();
            let transcripts: Vec<&_> = chunk.iter().map(|p| &p.transcript).collect();
            if !warmed {
                // First launch per tile size includes JIT compilation; time a second run.
                let ticket = model.submit(bucket, &waves, false)?;
                model.wait_aligned(ticket, &mut aligner, &transcripts, vocab.blank)?;
                warmed = true;
            }
            let ticket = model.submit(bucket, &waves, false)?;
            model.synchronize_compute()?;
            let started = Instant::now();
            let (gpu, _) = model.wait_aligned(ticket, &mut aligner, &transcripts, vocab.blank)?;
            gpu_s += started.elapsed().as_secs_f64();
            for (c, g) in cpu.iter().zip(&gpu) {
                let (Ok(c), Ok(g)) = (c, g) else { bail!("alignment failed: cpu {c:?} gpu {g:?}") };
                items += 1;
                let same = c
                    .tokens
                    .iter()
                    .zip(&g.tokens)
                    .all(|(a, b)| a.start_frame == b.start_frame && a.end_frame == b.end_frame);
                identical_paths += usize::from(same);
                max_score_diff = max_score_diff.max((c.path_log_prob - g.path_log_prob).abs());
                for (a, b) in c.tokens.iter().zip(&g.tokens) {
                    for d in [a.start_frame.abs_diff(b.start_frame), a.end_frame.abs_diff(b.end_frame)] {
                        *hist.entry(d).or_default() += 1;
                        boundaries += 1;
                    }
                }
            }
        }
    }
    println!(
        "{items} clips: identical token spans in {identical_paths}; max |path log-prob difference| {max_score_diff:.4}"
    );
    println!("token boundary difference (frames): count");
    for (d, n) in &hist {
        println!("  {d:>3}: {n:>6} ({:.3}%)", *n as f64 * PERCENT / boundaries.max(1) as f64);
    }
    println!(
        "alignment wall time after the encoder: CPU (one thread) {:.2} ms, GPU incl. copies {:.2} ms per clip",
        cpu_s * MS_PER_SECOND / items as f64,
        gpu_s * MS_PER_SECOND / items as f64
    );
    Ok(())
}

fn durations(eval_dir: &Path) -> Result<()> {
    let clips = evaluation::load_clips(eval_dir, None)?;
    let mut d: Vec<f64> = Vec::new();
    for c in &clips {
        let reader = hound::WavReader::open(&c.wav)?;
        d.push(reader.duration() as f64 / f64::from(reader.spec().sample_rate));
    }
    d.sort_by(f64::total_cmp);
    println!("{} clips; seconds: min {:.1}", d.len(), d[0]);
    /// Quantiles of the duration distribution printed by `durations`.
    const DURATION_QUANTILES: [f64; 5] = [0.25, 0.5, 0.75, 0.9, 0.95];
    for q in DURATION_QUANTILES {
        println!("  p{:.0}: {:.1}", q * PERCENT, evaluation::percentile(&d, q));
    }
    println!("  max: {:.1}", d[d.len() - 1]);
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();
    let cli = Cli::parse();
    match cli.command {
        Command::Reference { model, threads } => reference(model, &cli.models_dir, threads),
        Command::Score { model, backend, engine, cuda_graphs, eval_dir, lang, out, threads, batch, pad_to_bucket } => {
            score(
                model,
                &cli.models_dir,
                backend,
                engine.as_deref(),
                cuda_graphs,
                &eval_dir,
                lang.as_deref(),
                out,
                threads,
                batch,
                pad_to_bucket,
            )
        }
        Command::Report { file, eval_dir, start_offset_ms, end_offset_ms } => {
            let mut scores: ScoreFile = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
            for word in scores.clips.iter_mut().filter_map(|c| c.alignment.as_mut()).flat_map(|a| a.words.iter_mut()) {
                word.start = word.start.map(|t| t - start_offset_ms / MS_PER_SECOND);
                word.end = word.end.map(|t| t + end_offset_ms / MS_PER_SECOND);
            }
            let clips = evaluation::load_clips(&eval_dir, None)?;
            let by_id: BTreeMap<(&str, &str), &evaluation::Clip> =
                clips.iter().map(|c| ((c.lang.as_str(), c.id.as_str()), c)).collect();
            let matched: Vec<evaluation::Clip> = scores
                .clips
                .iter()
                .map(|r| {
                    by_id.get(&(r.lang.as_str(), r.id.as_str())).map(|c| (*c).clone()).context("clip not in eval set")
                })
                .collect::<Result<_>>()?;
            println!("{} {}", scores.model, scores.backend);
            report(&matched, &scores.clips)
        }
        Command::GpuCheck { engine, eval_dir, batch } => gpu_check(&cli.models_dir, &engine, &eval_dir, batch),
        Command::Diff { a, b } => diff(&a, &b),
        Command::Durations { eval_dir } => durations(&eval_dir),
        Command::Load(args) => load_support::run(args),
    }
}
