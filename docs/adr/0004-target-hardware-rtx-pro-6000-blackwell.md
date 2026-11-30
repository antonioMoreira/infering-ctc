# 0004. Target hardware: one RTX PRO 6000 Blackwell Server Edition

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

Production runs on a server with 20 vCPU, 80 GB RAM and one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, compute capability 12.0, 600 W), shared with a vLLM ASR model.

## Decision

Target a single GPU of this model, compute capability 12.0 (sm_120), with CUDA 13. The exact driver version is deferred.

## Consequences

- TensorRT engines and kernel tuning are produced for sm_120 on the target machine.
- The development laptop (RTX 3050 Laptop, sm_86, 4 GB) is for correctness only; its performance numbers do not transfer, and it has no FP8.
- The CTC server must coexist with vLLM for GPU memory and compute (see [0007](0007-mig-gpu-partitioning.md)).
- With 20 vCPUs, CPU-side work (audio decoding, features, alignment) can become the bottleneck before the GPU does.
