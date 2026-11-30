# 0008. cuTile Rust for custom kernels

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

Work around the TensorRT engine (feature extraction, forced alignment) would otherwise run on the 20 vCPUs. Learning cuTile is also a goal of this project.

## Decision

Write custom GPU kernels outside the TensorRT engine with cuTile Rust (`cutile-rs`, from [NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust)). First candidates: the log-mel front end and batched Viterbi forced alignment.

## Consequences

- Each kernel needs a CPU reference implementation to check it against.
- cuTile Rust is experimental and needs CUDA 13.3 and a recent driver; the laptop's driver must be upgraded before kernels can run there.
- Kernels must share CUDA streams and device buffers with the TensorRT engine; whether `cutile-rs` exposes raw pointers and streams is still to be checked.
