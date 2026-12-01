# 0002. ONNX as the model format

- **Status:** Superseded by 0012
- **Date:** 2026-11-30

## Context

The models are NeMo checkpoints. TensorRT needs the full compute graph, and `.safetensors` holds only weights, which would mean rewriting each model in Rust.

## Decision

Export each model's encoder and CTC head from NeMo to ONNX, and build TensorRT engines from the ONNX files.

## Consequences

- Export and accuracy checks (NeMo vs. ONNX vs. TensorRT outputs) run in a separate Python pixi environment, not in the server.
- Dynamic axes (batch, time) must be declared at export and matched by TensorRT optimization profiles.
- Custom GPU kernels cannot live inside the ONNX graph; they run around the engine (see [0008](0008-cutile-rust-for-custom-kernels.md)).
