# 0012. Published ONNX exports of omniASR CTC

- **Status:** Accepted
- **Date:** 2026-12-01
- **Supersedes:** [0002](0002-onnx-as-model-format.md)

## Context

TensorRT needs a full compute graph, and exporting omniASR from fairseq2 needs Python. The [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) project publishes [ONNX exports of omniASR CTC](https://csukuangfj.github.io/sherpa/onnx/omnilingual-asr/models.html) 300M and 1B (Apache 2.0) with a `tokens.txt` vocabulary.

## Decision

Use sherpa-onnx's float32 ONNX exports as the model files, pinned by URL and SHA-256. Build TensorRT engines from them in Rust through TensorRT's ONNX parser, and use sherpa-onnx's Rust API (ONNX Runtime, CPU) as the reference for engine output.

## Consequences

- No in-house export; ONNX stays the model format between the published files and TensorRT.
- The exports are from 2025-11-12, so they are Meta's first omniASR checkpoints, not the `_v2` ones.
- A third-party export must be verified: checksum, the test audio shipped with it, and character error rate on our evaluation set.
- The int8 files are quantized for ONNX Runtime; TensorRT builds its own FP16/BF16 (later FP8) engines from the float32 files.
- Dynamic axes (batch, time) are whatever the export declares; TensorRT optimization profiles must match them.
- Custom GPU kernels still run around the engine, not inside the ONNX graph ([0008](0008-cutile-rust-for-custom-kernels.md)).
