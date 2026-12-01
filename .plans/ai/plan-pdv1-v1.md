# Plan: project description v1, first implementation steps

- **Implements:** [`docs/project-description-v1.md`](../../docs/project-description-v1.md)
- **Draft:** [`.plans/draft/plan-pdv1-v1.md`](../draft/plan-pdv1-v1.md)
- **Environment:** an RTX PRO 6000 Blackwell Server Edition machine ([ADR 0010](../../docs/adr/0010-develop-on-rtx-pro-6000.md))

## Status (2026-12-01)

| Phase | State |
|---|---|
| 0. Machine and environments | Done. TensorRT from conda-forge ([ADR 0015](../../docs/adr/0015-tensorrt-10-from-conda-forge.md)). |
| 1. Model files and choice | Done. 300M chosen ([ADR 0018](../../docs/adr/0018-omniasr-ctc-300m-chosen.md)); reference runner is ONNX Runtime through `ort` ([ADR 0016](../../docs/adr/0016-onnx-runtime-reference-runner.md)). |
| 2. TensorRT engines | Done, with a caveat: 99.98% (FP16) of boundaries within one frame of ONNX Runtime, not all; padding without an attention mask moves a few boundaries. |
| 3. Rust server | Done. gRPC ([ADR 0017](../../docs/adr/0017-grpc-local-rpc.md)), scheduler, metrics, load generator. |
| 4. cuTile Rust kernels | Done. Identical paths to the CPU reference; default in the server ([ADR 0019](../../docs/adr/0019-gpu-alignment-by-default.md)). |
| 5. Measurement | Partly: throughput, latency, CPU use and Nsight bottlenecks measured next to an idle vLLM; vLLM under load or capped, MIG and FP8 not done (see [measurements](../../docs/measurements-v1.md#not-measured-yet)). |

## Goal

A first working path from (audio, transcript) to word timestamps on the target GPU: the chosen multilingual CTC model running as a TensorRT engine behind a Rust server, with alignment checked against a CPU reference and measured next to vLLM.

## Out of scope for v1

- Production deployment (Cloud Run or VM) and autoscaling.
- Choosing between MIG and a vLLM memory cap; v1 only measures both ([ADR 0007](../../docs/adr/0007-mig-gpu-partitioning.md)).
- FP8 and NVFP4 beyond a first measurement.

## Phase 0: machine and environments

1. Record the machine: GPU name, driver, compute capability, total and free GPU memory, CPU model and core count. Note how much memory vLLM leaves free; that is the development budget.
2. Confirm the driver is ≥ 610.43 (needed by cuTile Rust with CUDA 13.3).
3. One pixi environment ([ADR 0011](../../docs/adr/0011-rust-only-codebase.md)): CUDA 13 toolkit, TensorRT and `system-requirements.cuda`. TensorRT is not on conda-forge: choose between NVIDIA's PyPI wheels through `[pypi-dependencies]` (pixi then needs a Python interpreter as an installer only) and NVIDIA's tarball through a pixi task, and record the choice in an ADR.
4. Cargo workspace skeleton from [ADR 0014](../../docs/adr/0014-source-layout-by-pipeline-stage.md): the main crate with empty modules and the `compile`, `serve` and `evaluate` binaries, plus a `tensorrt-sys` crate that links the pixi-provided TensorRT and prints its version.
5. Stop ignoring `pixi.lock` and `Cargo.lock` in `.gitignore` and commit both; ignore the downloaded model and engine directories.

**Done when:** `pixi run` builds the workspace, the `tensorrt-sys` smoke test prints the TensorRT version, and the machine facts are written down.

## Phase 1: model files and choice

1. `model_compilation`: a manifest with the URL and SHA-256 of sherpa-onnx's float32 `omniASR_CTC_300M` and `omniASR_CTC_1B` exports and their `tokens.txt` ([ADR 0012](../../docs/adr/0012-published-onnx-exports.md)); the `compile` binary downloads and verifies them.
2. Inspect each ONNX graph from Rust: input and output names, shapes and dynamic axes, opset.
3. Reference runner: sherpa-onnx's Rust API (ONNX Runtime, CPU) producing per-frame logits and greedy CTC text. Check it on the test audio shipped with each export.
4. Build the evaluation set: Brazilian PT, ES and EN audio with reference word timings (hand-corrected samples, a public dataset with word timings, or Montreal Forced Aligner output produced outside the project environment), clips under 40 s.
5. `text_normalization`: normalize transcripts to the model's alphabet, tokenize with `tokens.txt`, keep a map from tokens back to the original words.
6. `forced_alignment` on the CPU: log-softmax, gather the transcript's tokens, Viterbi over the CTC trellis, token and word times. It also reports when alignment is impossible (fewer frames than tokens plus repeats).
7. `evaluation`: score both models by word-boundary error against the references, plus character error rate as a sanity check of the third-party export, and record the choice in a new ADR (closing [ADR 0013](../../docs/adr/0013-omniasr-ctc-model-candidates.md)'s comparison).

**Done when:** one model is chosen by measured word-timestamp error, using only Rust code and the published ONNX files.

## Phase 2: TensorRT engines

1. Pick length buckets from the evaluation set's duration distribution (up to 40 s).
2. `compile` builds FP16 and BF16 engines for sm_120 through TensorRT's ONNX parser, with one optimization profile per bucket.
3. Compare engine output with the sherpa-onnx reference runner: word boundaries from the CPU aligner identical or within one frame.
4. Add a pixi task that runs `compile`, so engines are always built on the target GPU and TensorRT version.

**Done when:** engines for every bucket give the same alignments as the ONNX Runtime reference within one frame.

## Phase 3: Rust server

1. Fill in the modules from [ADR 0014](../../docs/adr/0014-source-layout-by-pipeline-stage.md): config (model, buckets, limits), an engine backend trait in `acoustic_model`, and the scheduler, RPC and metrics in `serving`. Follow the `AGENTS.md` rules (named constants, no magic numbers).
2. TensorRT backend over `tensorrt-sys`: engine loading, execution contexts per profile, pinned host buffers, copies overlapped with compute on separate CUDA streams, CUDA graphs per bucket.
3. Scheduler: a continuously running loop that takes queued requests, groups them by bucket up to a frame budget, runs one batched encoder pass and one batched alignment pass, and returns each result as soon as it is ready.
4. Alignment: port the CPU reference to Rust and use it on the server until the GPU kernels exist.
5. Local RPC for `inference-orchestrator` (protocol from [open questions](../../docs/project-open-questions-v1.md); gRPC over loopback or a Unix socket), with a request/response schema for audio, transcript and timestamps.
6. Metrics: per-request latency (p50/p99), batch occupancy, padding ratio, queue length, GPU time per audio second.
7. Load generator that replays bursts of concurrent alignment requests from the evaluation set.

**Done when:** the load generator gets correct alignments from the server under burst load, and the metrics are visible.

## Phase 4: cuTile Rust kernels

1. Check that `cutile-rs` can share a CUDA stream and device buffers with the TensorRT engine; if it cannot, record it in an ADR before going on.
2. Kernel 1: log-softmax over the vocabulary plus gathering the transcript's tokens, so only the needed log-probabilities leave the large output.
3. Kernel 2: batched Viterbi forced alignment.
4. Check both kernels against the CPU reference on the evaluation set (identical paths, or justified differences from floating-point ties).

**Done when:** the server runs alignment on the GPU with results matching the CPU reference.

## Phase 5: measurement

1. Latency and throughput with vLLM running, under a vLLM memory cap.
2. The same with MIG slices, if the machine allows enabling MIG.
3. CPU usage at peak load: whether 20 vCPUs keep up.
4. A first FP8 engine, gated on word-timestamp error.
5. Nsight Systems timelines for the main bottlenecks.
6. Write the results into `docs/` and the MIG decision into [ADR 0007](../../docs/adr/0007-mig-gpu-partitioning.md) or a new ADR.

**Done when:** there are measured numbers for both GPU-sharing options and the main bottleneck is known.
