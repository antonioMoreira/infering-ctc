# 0009. One multilingual CTC model

- **Status:** Superseded by 0013
- **Date:** 2026-11-30
- **Supersedes:** [0006](0006-one-ctc-model-per-language.md)

## Context

Per-language models mean three engines, three pipelines and a non-commercial licence for PT. The text to align is already known, so the model only needs to place it in time; it needs no language ID and is less sensitive to transcription errors.

## Decision

Serve one multilingual CTC model for PT, EN and ES. Start with Meta's [`omniASR_CTC_300M_v2`](https://github.com/facebookresearch/omnilingual-asr) (Apache 2.0). Choose the final model by word-timestamp error on PT (Brazilian), ES and EN, comparing:

- `omniASR_CTC_300M_v2` and `omniASR_CTC_1B_v2`.
- The auxiliary multilingual CTC model bundled in [`nvidia/canary-1b-v2`](https://huggingface.co/nvidia/canary-1b-v2) (CC-BY-4.0, NeMo, `timestamps_asr_model` files).

## Consequences

- One engine and one scheduler queue instead of three; no per-language routing.
- No non-commercial licence: Apache 2.0 or CC-BY-4.0.
- omniASR takes the raw 16 kHz waveform (no log-mel front end), outputs 20 ms frames (finer timestamps, less risk of more tokens than frames), has a ~10k-token vocabulary, and accepts inputs under 40 s.
- omniASR is built on fairseq2, so the ONNX export of [0002](0002-onnx-as-model-format.md) starts from fairseq2, not NeMo. This export is the main technical risk.
- 20 ms frames cost about 4x more encoder frames per second of audio than an 80 ms FastConformer.
- For [0008](0008-cutile-rust-for-custom-kernels.md), the log-mel kernel only applies if the Canary CTC model wins; log-softmax plus gathering the transcript's tokens over the large vocabulary becomes a kernel candidate.
- An evaluation set with reference word timings is needed for PT, ES and EN.
