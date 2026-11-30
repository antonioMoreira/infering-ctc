# infering-ctc: what can be done on the development laptop (v1)

- **Date:** 2026-11-30
- **Related:** [project description v1](project-description-v1.md), [open questions v1](project-open-questions-v1.md)

The laptop has an RTX 3050 Laptop GPU (sm_86, 4 GB) and driver 595.99 (CUDA 13.2). The target is an RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB), see [ADR 0004](adr/0004-target-hardware-rtx-pro-6000-blackwell.md).

- **Fully here:** ONNX export and accuracy checks for the candidate models (omniASR 300M and 1B fit in 4 GB in FP16); the word-timestamp evaluation that picks the model; text normalization and tokenization; a CPU reference for Viterbi alignment; the Rust server skeleton (scheduler, per-model config, local RPC, metrics); a load generator that replays bursts of alignment requests; pixi environments and the container image.
- **Here for correctness, re-measured on the target:** TensorRT backend (FFI, optimization profiles, FP16, pinned memory, copy/compute overlap, CUDA graphs); Nsight Systems profiling. The 4 GB of VRAM is a useful stand-in for a tight memory budget next to vLLM.
- **After a laptop driver upgrade:** cuTile Rust kernels (front end, alignment), checked against the CPU reference.
- **Only on the target:** real latency and throughput; FP8; sm_120 tuning; behaviour next to vLLM, with and without MIG; whether 20 vCPUs keep up.
