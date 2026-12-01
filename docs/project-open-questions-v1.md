# infering-ctc: open questions and risks (v1)

- **Date:** 2026-11-30
- **Related:** [project description v1](project-description-v1.md), [implementation plan v1](../.plans/ai/plan-pdv1-v1.md), [measurements v1](measurements-v1.md)

- **Model choice:** resolved: 300M chosen on a FLEURS + MFA evaluation set ([ADR 0018](adr/0018-omniasr-ctc-300m-chosen.md), [evaluation set](evaluation-set-v1.md)). Open: both models start words about 50 ms late and end them about 40 ms early; a boundary calibration is not done yet ([measurements](measurements-v1.md)).
- **Third-party export:** verified: checksums, the shipped test audio and CER 4.0% (300M) on the evaluation set. The `_v2` checkpoints, a masked export or an FP8 (Q/DQ) export would all need a one-time Python step, which [ADR 0011](adr/0011-rust-only-codebase.md) rules out without a new ADR.
- **omniASR limits:** inputs under 40 s; 50 frames per second; a ~10k-token vocabulary makes each frame's output large.
- **MIG:** see [ADR 0007](adr/0007-mig-gpu-partitioning.md). Fixed 24/48/96 GB slices, vLLM capped at 48 GB, and no documented MIG on Cloud Run.
- **Deployment platform:** Cloud Run (`nvidia-rtx-pro-6000`) or a VM (EC2 G7e / Compute Engine G4). This decides MIG, driver control and cold-start handling.
- **Orchestrator interface:** resolved: gRPC, `proto/aligner.proto` ([ADR 0017](adr/0017-grpc-local-rpc.md)).
- **Segment lengths:** maximum audio length per request, at most 40 s for omniASR. Full-attention encoders grow in memory and time with the square of the length.
- **Alignment feasibility:** CTC needs at least as many frames as tokens plus repeated adjacent tokens. At 20 ms frames this is rarely a problem, but the server must detect and report it.
- **Text mismatch:** vLLM's transcript may contain characters, numbers or casing outside a model's alphabet; normalization must be reversible to map times back onto the original words.
- **TensorRT packaging:** resolved: TensorRT 10.16 from conda-forge ([ADR 0015](adr/0015-tensorrt-10-from-conda-forge.md)). TensorRT 11 needs an ONNX precision conversion first.
- **ONNX graph and TensorRT:** resolved: the export parses as is, with dynamic batch and sample axes. Open: it has no attention mask, so zero-padding changes a few boundaries by up to 13 frames ([measurements](measurements-v1.md)).
- **cuTile Rust:** resolved: it shares TensorRT's stream and buffers; the alignment kernels match the CPU reference ([ADR 0019](adr/0019-gpu-alignment-by-default.md)). Open: the Viterbi kernel is latency-bound and takes 20% of GPU time under load.
