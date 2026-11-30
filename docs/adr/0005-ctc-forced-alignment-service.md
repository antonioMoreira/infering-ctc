# 0005. CTC forced-alignment service behind the orchestrator

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

The vLLM ASR model produces the transcript. The product also needs timestamps for that transcript, and audio arrives as streams.

## Decision

The CTC server does forced alignment: it receives audio plus the known transcript and returns token and word timestamps. It is called only by the local orchestrator process (`inference-orchestrator`), never directly by clients.

## Consequences

- No CTC transcription or beam search: the CTC output is only used to score frames for a Viterbi alignment of the given text.
- Each request is a self-contained (audio segment, text) pair, so the encoder needs no streaming state between requests.
- The orchestrator owns client streaming, segmentation and calls to vLLM; the CTC server's interface is a local RPC (protocol still open).
