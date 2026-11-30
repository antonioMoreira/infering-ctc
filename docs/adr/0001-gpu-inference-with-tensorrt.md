# 0001. GPU inference with TensorRT

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

The CTC models must serve many concurrent requests next to a vLLM ASR model on the same GPU. A CPU server cannot match the GPU's throughput, and TensorRT-LLM targets autoregressive decoders with a KV cache, which a CTC encoder does not have.

## Decision

Run the CTC encoders on the GPU with plain TensorRT engines, driven from a Rust server. No CPU serving path and no TensorRT-LLM.

## Consequences

- One forward pass per request; batching is done by our own scheduler, not by an LLM engine's in-flight batching.
- TensorRT has no official Rust binding: we need a thin FFI layer over its C++ runtime (or the ONNX Runtime TensorRT execution provider as a fallback).
- Engines are tied to the GPU architecture and TensorRT version, so they are built for the target GPU (see [0004](0004-target-hardware-rtx-pro-6000-blackwell.md)).
- A CPU ONNX Runtime run may still be used as a test reference, not for serving.
