# 0015. TensorRT 10 from conda-forge

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

[0003](0003-pixi-for-external-dependencies.md) and [0011](0011-rust-only-codebase.md) left TensorRT's packaging open (PyPI wheels or NVIDIA's tarball); conda-forge now ships `libnvinfer` and `libnvonnxparser` 10.16 and 11.5 for CUDA 13, and TensorRT 11 is always strongly typed (no FP16/BF16 builder flags).

## Decision

Take TensorRT 10.16 (`libnvinfer-devel`, `libnvonnxparser-devel`) from conda-forge in the single pixi environment, and build FP16/BF16 engines with TensorRT's builder precision flags from the float32 ONNX file.

## Consequences

- No Python interpreter, wheel or tarball task: `pixi install` provides headers and libraries, and `tensorrt-sys` links them through `TENSORRT_ROOT`.
- TensorRT picks per-layer precision itself; reductions and powers of decomposed layer norms can be pinned to FP32 (`--fp32-normalization`).
- Moving to TensorRT 11 needs an ONNX precision conversion (FP16/BF16 graph with FP32 normalization islands) written in Rust, and a new ADR.
