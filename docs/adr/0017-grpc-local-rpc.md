# 0017. gRPC over loopback or a Unix socket for the orchestrator

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The interface between `inference-orchestrator` and the CTC server was open ([open questions](../project-open-questions-v1.md)); requests carry a few hundred KB of audio and a transcript, on the same host.

## Decision

Serve the `infering_ctc.v1.Aligner` gRPC service (`proto/aligner.proto`, tonic) on `[::1]:50061` by default, or on a Unix domain socket (`listen = "unix:/path"`), with audio as mono 16-bit PCM bytes plus its sample rate.

## Consequences

- The orchestrator needs only a gRPC client generated from `proto/aligner.proto`; responses map times back onto the transcript's words by byte offsets.
- Queue overflow is `RESOURCE_EXHAUSTED`, unalignable input `FAILED_PRECONDITION`, bad audio `INVALID_ARGUMENT`.
- Metrics are a separate Prometheus text endpoint (`[::1]:9461`), not part of the gRPC schema.
