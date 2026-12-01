# 0014. Source layout by pipeline stage

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The code needs module names that match the request pipeline in the [project description](../project-description-v1.md) and standard speech and inference terms; "preprocessing" is ambiguous in speech, where it means signal processing before the model.

## Decision

Name the modules after pipeline stages:

- `model_compilation`: fetch and verify the ONNX file, build TensorRT engines per optimization profile (offline).
- `acoustic_frontend`: audio decoding, resampling to 16 kHz, waveform normalization.
- `acoustic_model`: TensorRT runtime (engines, execution contexts, CUDA streams).
- `text_normalization`: transcript normalization and tokenization, with a map back to the original words.
- `forced_alignment`: log-softmax, gathering the transcript's tokens, CTC Viterbi, token and word times.
- `serving`: batch scheduler, local RPC, metrics.
- `evaluation`: word-boundary error against reference timings.

Binaries in `src/bin/`: `compile`, `serve`, `evaluate`. TensorRT FFI bindings live in a separate `tensorrt-sys` crate of a Cargo workspace.

## Consequences

- `unsafe` FFI code and the C++ build setup stay out of the main crate.
- Engine building runs as its own binary, so it is always done on the target GPU and TensorRT version.
