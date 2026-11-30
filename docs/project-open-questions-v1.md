# infering-ctc: open questions and risks (v1)

- **Date:** 2026-11-30
- **Related:** [project description v1](project-description-v1.md), [development laptop v1](development-laptop-v1.md)

- **Model choice:** needs an evaluation set with reference word timings for Brazilian PT, ES and EN (e.g. Montreal Forced Aligner output or hand-corrected samples).
- **omniASR export:** the ONNX export starts from fairseq2, not NeMo, and is less proven.
- **omniASR limits:** inputs under 40 s; 50 frames per second (about 4x the encoder frames of an 80 ms FastConformer); a ~10k-token vocabulary makes each frame's output large.
- **MIG:** see [ADR 0007](adr/0007-mig-gpu-partitioning.md). Fixed 24/48/96 GB slices, vLLM capped at 48 GB, and no documented MIG on Cloud Run.
- **Deployment platform:** Cloud Run (`nvidia-rtx-pro-6000`) or a VM (EC2 G7e / Compute Engine G4). This decides MIG, driver control and cold-start handling.
- **Orchestrator interface:** protocol between `inference-orchestrator` and the CTC server (gRPC over loopback or a Unix socket are the obvious options) and the request/response schema.
- **Segment lengths:** maximum audio length per request, at most 40 s for omniASR. Full-attention encoders grow in memory and time with the square of the length.
- **Alignment feasibility:** CTC needs at least as many frames as tokens plus repeated adjacent tokens. At 20 ms frames this is rarely a problem; at 80 ms (Canary CTC) fast speech can come close. The server must detect and report it either way.
- **Text mismatch:** vLLM's transcript may contain characters, numbers or casing outside a model's alphabet; normalization must be reversible to map times back onto the original words.
- **TensorRT packaging:** not on conda-forge; NVIDIA PyPI wheels through pixi still to be confirmed.
- **cuTile Rust:** experimental, needs CUDA 13.3; interoperability with TensorRT streams and buffers unverified.
