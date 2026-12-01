# 0011. Rust-only codebase

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Python was planned only to export models to ONNX and to check the exports ([0002](0002-onnx-as-model-format.md)); published ONNX exports remove that need ([0012](0012-published-onnx-exports.md)).

## Decision

All project code is Rust. There is no Python code and no Python pixi environment; one pixi environment holds the CUDA toolkit and TensorRT.

## Consequences

- Replaces the separate Python export environment listed in [0003](0003-pixi-for-external-dependencies.md)'s consequences; 0003's decision stands.
- If TensorRT comes from NVIDIA's PyPI wheels, pixi needs a Python interpreter to install them; that interpreter is an installer only, never a code dependency. NVIDIA's tarball through a pixi task avoids it.
- External tools for evaluation references (e.g. Montreal Forced Aligner) are not project dependencies; if used, they run outside the project environment.
- Anything that needs the original PyTorch/fairseq2 model (a new export, a v2 checkpoint) needs a new ADR.
