# infering-ctc: open questions and risks (v1)

- **Date:** 2026-11-30
- **Related:** [project description v1](project-description-v1.md), [implementation plan v1](../.plans/ai/plan-pdv1-v1.md)

- **Model choice:** needs an evaluation set with reference word timings for Brazilian PT, ES and EN (hand-corrected samples, a public dataset with word timings, or Montreal Forced Aligner output produced outside the project environment).
- **Third-party export:** the model files are sherpa-onnx's exports of the first omniASR checkpoints ([ADR 0012](adr/0012-published-onnx-exports.md)); they must be verified, and if they align poorly the `_v2` checkpoints need a one-time Python export, which [ADR 0011](adr/0011-rust-only-codebase.md) rules out without a new ADR.
- **omniASR limits:** inputs under 40 s; 50 frames per second; a ~10k-token vocabulary makes each frame's output large.
- **MIG:** see [ADR 0007](adr/0007-mig-gpu-partitioning.md). Fixed 24/48/96 GB slices, vLLM capped at 48 GB, and no documented MIG on Cloud Run.
- **Deployment platform:** Cloud Run (`nvidia-rtx-pro-6000`) or a VM (EC2 G7e / Compute Engine G4). This decides MIG, driver control and cold-start handling.
- **Orchestrator interface:** protocol between `inference-orchestrator` and the CTC server (gRPC over loopback or a Unix socket are the obvious options) and the request/response schema.
- **Segment lengths:** maximum audio length per request, at most 40 s for omniASR. Full-attention encoders grow in memory and time with the square of the length.
- **Alignment feasibility:** CTC needs at least as many frames as tokens plus repeated adjacent tokens. At 20 ms frames this is rarely a problem, but the server must detect and report it.
- **Text mismatch:** vLLM's transcript may contain characters, numbers or casing outside a model's alphabet; normalization must be reversible to map times back onto the original words.
- **TensorRT packaging:** not on conda-forge. NVIDIA's PyPI wheels through pixi need a Python interpreter as an installer; NVIDIA's tarball through a pixi task does not. Still to be chosen.
- **ONNX graph and TensorRT:** whether the sherpa-onnx export parses in TensorRT as is, and which dynamic axes it declares.
- **cuTile Rust:** experimental, needs CUDA 13.3; interoperability with TensorRT streams and buffers unverified.
