# 0018. omniASR CTC 300M chosen

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

[0013](0013-omniasr-ctc-model-candidates.md) left the choice between `omniASR_CTC_300M` and `omniASR_CTC_1B` to word-timestamp error on PT, ES and EN ([measurements](../measurements-v1.md)).

## Decision

Serve `omniASR_CTC_300M`: on 120 FLEURS clips with MFA reference timings it has a lower word-boundary error than 1B (63 vs 73 ms mean raw, 42 vs 44 ms after per-model offset calibration) at 2.3× less compute.

## Consequences

- 1B transcribes better (CER 2.5% vs 4.0%) but that does not matter for forced alignment of a known transcript.
- Smaller engine and activations: more room next to vLLM and larger batches per bucket.
- Both models show the same CTC bias (starts late, ends early); a boundary calibration is a follow-up, not part of this choice.
