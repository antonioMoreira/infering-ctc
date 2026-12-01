# 0010. Develop on an RTX PRO 6000 machine

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The laptop (RTX 3050 Laptop, sm_86, 4 GB, driver 595.99) can only check correctness: its performance numbers do not transfer, it has no FP8, and its driver is too old for cuTile Rust.

## Decision

Develop directly on a machine with the target GPU, an RTX PRO 6000 Blackwell Server Edition ([0004](0004-target-hardware-rtx-pro-6000-blackwell.md)). The laptop is no longer a development environment.

## Consequences

- TensorRT engines, cuTile kernels and measurements are produced on the same GPU architecture as production (sm_120).
- The laptop notes in [0004](0004-target-hardware-rtx-pro-6000-blackwell.md) and [0008](0008-cutile-rust-for-custom-kernels.md) no longer apply.
- If the development GPU is shared with vLLM, development must fit in the memory vLLM leaves free.
- The first steps are planned in [`.plans/ai/plan-pdv1-v1.md`](../../.plans/ai/plan-pdv1-v1.md).
