# 0016. ONNX Runtime through `ort` as the reference runner

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

[0012](0012-published-onnx-exports.md) named sherpa-onnx's Rust API as the CPU reference, but that API returns recognized text, not the per-frame logits alignment and engine comparison need.

## Decision

Run the published ONNX files with ONNX Runtime 1.32 (conda-forge `onnxruntime-cpp`) through the `ort` crate, loaded dynamically from the pixi environment (`ORT_DYLIB_PATH`), with the sherpa-onnx front end reimplemented in Rust (zero-mean, unit-variance waveform, blank id 0).

## Consequences

- The reference gives per-frame logits; greedy CTC text on the shipped test audio matches sherpa-onnx's documented output.
- `ort` downloads nothing at build time; the ONNX Runtime version is pinned by `pixi.lock`.
- The reference only runs offline (evaluation, engine checks), never in the server.
