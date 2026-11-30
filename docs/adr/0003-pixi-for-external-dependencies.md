# 0003. Pixi for external dependencies

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

The project needs non-Cargo dependencies (CUDA toolkit, TensorRT, Python export tooling) and they must be isolated from the host.

## Decision

Declare every non-Cargo dependency in `pixi.toml`. Cargo keeps managing Rust crates.

## Consequences

- Separate pixi environments for model export (Python, NeMo, ONNX) and for the GPU server (CUDA 13, TensorRT).
- TensorRT is not on conda-forge; it likely comes from NVIDIA's PyPI wheels through `[pypi-dependencies]`, to be confirmed.
- Crates that download native binaries at build time must be configured to use the pixi-provided libraries instead.
- `pixi.lock` and `Cargo.lock` should be committed for reproducible builds.
- The GPU driver is a host component; pixi can only declare it as a system requirement.
