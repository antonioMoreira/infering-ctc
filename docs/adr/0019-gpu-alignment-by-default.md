# 0019. Forced alignment on the GPU by default

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The cuTile kernels ([0008](0008-cutile-rust-for-custom-kernels.md)) give the same token spans as the CPU aligner on the whole evaluation set, and CPU alignment copies every request's full `[frames, 9,812]` logits to the host ([measurements](../measurements-v1.md)).

## Decision

The server aligns on the GPU (`alignment = "gpu"`, the default): the kernels run on the engine's compute stream over its logits buffer and only the Viterbi path is copied back; batches with a transcript longer than the largest trellis tile (2,047 tokens) and `alignment = "cpu"` use the CPU pool.

## Consequences

- Twice the throughput (283 vs 145 requests/s at saturation) and less than half the single-request latency (10 vs 25 ms p50), with 1.3 instead of 4.7 busy vCPUs.
- Alignment kernels take about 30% of GPU time under load, competing with the encoder; the Viterbi forward kernel is the next optimization target.
- Start-up compiles 7 kernel variants (about 3 s with the on-disk JIT cache), and the server needs `tileiras` from the CUDA toolkit at run time (`CUDA_TOOLKIT_PATH`, set by pixi).
