# 0013. One multilingual model: omniASR CTC 300M or 1B

- **Status:** Accepted
- **Date:** 2026-12-01
- **Supersedes:** [0009](0009-one-multilingual-ctc-model.md)

## Context

[0009](0009-one-multilingual-ctc-model.md) chose one multilingual CTC model and compared omniASR `_v2` checkpoints with the Canary-1B-v2 auxiliary CTC model; with a Rust-only codebase ([0011](0011-rust-only-codebase.md)) only models with published ONNX exports remain ([0012](0012-published-onnx-exports.md)).

## Decision

Serve one multilingual CTC model for PT, EN and ES. Start with `omniASR_CTC_300M` and compare it with `omniASR_CTC_1B`, both from sherpa-onnx's exports, by word-timestamp error on PT (Brazilian), ES and EN.

## Consequences

- One engine and one scheduler queue; no per-language routing; Apache 2.0 licence.
- The Canary-1B-v2 auxiliary CTC model is out (it needs NeMo to export), and so is any log-mel front end: both candidates take the raw 16 kHz waveform.
- 20 ms output frames, a ~10k-token vocabulary and inputs under 40 s, as in 0009.
- If neither checkpoint aligns well enough, the `_v2` checkpoints need a one-time export and a new ADR.
- An evaluation set with reference word timings is needed for PT, ES and EN.
