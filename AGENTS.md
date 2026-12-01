# Agent instructions

## Markdown

- Do not hard-wrap prose. Write each paragraph, list item, table cell or blockquote line as one line, however long, and let the editor soft-wrap it.

  Wrong:

  ```markdown
  - **Source.** <https://huggingface.co/TEN-framework/ten-vad>: `src/onnx_model/ten-vad.onnx`. The
    front end comes from `src/aed.cc`, `src/pitch_est.cc` and `src/biquad.cc` in the same repo.
  ```

  Right:

  ```markdown
  - **Source.** <https://huggingface.co/TEN-framework/ten-vad>: `src/onnx_model/ten-vad.onnx`. The front end comes from `src/aed.cc`, `src/pitch_est.cc` and `src/biquad.cc` in the same repo.
  ```

- Line breaks are only for structure: between paragraphs, list items, headings, table rows, and inside code blocks.

## Architecture decision records (ADRs)

- Record every architecture or technology decision as an ADR in `docs/adr/`, one decision per file, named `NNNN-short-kebab-title.md` with a four-digit sequence number (e.g. `0001-gpu-inference-with-tensorrt.md`). Add a line for it to `docs/adr/README.md`.
- Keep ADRs very small and direct: a title, then `Status`, `Date`, `Context`, `Decision` and `Consequences`, each one sentence or a few bullets. No background essays; link to `docs/` or other ADRs instead.

  ```markdown
  # 0001. GPU inference with TensorRT

  - **Status:** Accepted
  - **Date:** 2026-11-30

  ## Context

  One sentence on the problem or constraint.

  ## Decision

  One or two sentences on what we do.

  ## Consequences

  - What this makes easier, harder, or rules out.
  ```

- `Status` is one of `Proposed`, `Accepted`, `Rejected` or `Superseded by NNNN`. Never rewrite the decision of an accepted ADR: write a new ADR and mark the old one `Superseded by NNNN`.

## Plans

- `.plans/` holds implementation plans only. Never use it for project documentation; that belongs in `docs/`.

  ```
  .plans/
  ├── draft/
  │   └── plan-pdv1-v1.md
  └── ai/
      └── plan-pdv1-v1.md
  ```

- Name plans `plan-<source>-v<N>.md`. `<source>` abbreviates the document the plan implements (e.g. `pdv1` = **p**roject **d**escription **v1**, `docs/project-description-v1.md`), and `v<N>` is the version of the plan itself.
- `draft/`: the user's draft. When asked to create one, keep it very simple, short bullet points only, because the user completes and reviews it.
- `ai/`: the agent-curated version of the draft with the same file name. It can be a complete, detailed plan (steps, dependencies, done criteria).

## Rust

- Do not use magic numbers. Give every literal with a meaning a named `const` with a doc comment that says what it is and why it has that value, and derive it from existing constants when possible (e.g. `i16::MIN`, `SAMPLE_RATE`). If the value is shared across modules, define it once and reuse it.

  Wrong:

  ```rust
  let sample = i16::from_le_bytes(bytes) as f32 / 32768.0;
  ```

  Right:

  ```rust
  /// Scale between 16-bit PCM and `f32` samples: `|i16::MIN|` (32768), so `i16::MIN` maps to exactly
  /// -1.0. `i16::MIN.abs()` would overflow `i16`.
  pub const I16_FULL_SCALE: f32 = i16::MIN.unsigned_abs() as f32;

  let sample = i16::from_le_bytes(bytes) as f32 / I16_FULL_SCALE;
  ```

- Obvious literals don't need a name: `0`, `1`, `2.0` in a formula like `x / 2.0`, or values inside tests whose meaning is given by the assertion.
