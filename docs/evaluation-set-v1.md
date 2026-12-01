# Evaluation set v1: forced-alignment references for PT, ES and EN

- **Date:** 2026-12-01
- **Location:** `data/eval/` (git-ignored; rebuild with the commands below). Used by `evaluate score` and `evaluate load`.

120 clips (40 Brazilian Portuguese, 40 Latin American Spanish, 40 US English), each under 40 s, with reference word start/end times from Montreal Forced Aligner (MFA). The reference times are themselves automatic alignments, not hand labels: treat them as a strong baseline, not ground truth.

## Layout

- `<lang>/<clip_id>.wav`: 16 kHz, mono, 16-bit PCM WAV (`<lang>` is `pt`, `es` or `en`). `<clip_id>` is `fleurs_<config>_<fleurs file stem>`.
- `<lang>/<clip_id>.txt`: the FLEURS raw transcription (case and punctuation kept), one line, UTF-8.
- `<lang>/<clip_id>.words.tsv`: `word<TAB>start_s<TAB>end_s` (3 decimals), one line per transcript word in order, silences omitted. Words are MFA's lowercase labels, except that when MFA split a hyphenated word (`cell-death` into `cell` + `death`) the pieces are merged back into one line labelled with the hyphenated word, spanning the first piece's start to the last piece's end, so the TSV has exactly one line per whitespace token of the transcript that contains a letter.
- `manifest.tsv`: `lang`, `clip_id`, `duration_s`, `num_words`, `source` for every clip.

## Source and licence

Audio and transcripts come from Google FLEURS, <https://huggingface.co/datasets/google/fleurs>, test split of configs `pt_br`, `es_419` and `en_us` (files `data/<config>/test.tsv` and `data/<config>/audio/test.tar.gz`), licensed CC-BY-4.0. The audio was converted from 32-bit float to 16-bit PCM with ffmpeg; it is otherwise unchanged (no trimming).

## Clip selection

- Excluded transcripts with digits or symbols (`0-9 % $ € £ & @ # / + = < > [ ] { } _ * ~ |`), which MFA dictionaries and G2P handle poorly.
- One recording per FLEURS sentence id per language. Durations stratified into bins 0-8, 8-12, 12-15, 15-20 and 20-40 s, filled from the longest bin down (long clips are scarce; English has only a handful over 20 s), alternating speaker gender, random seed 20261201. A pool of 60 candidates per language was aligned and the first 40 that passed the checks below were kept, in stratified order.
- Dropped (and replaced from the pool): clips MFA failed to align, clips with any `spn`/`<unk>` word, clips whose MFA words do not line up one-to-one with the transcript tokens, clips with a word longer than 2.0 s or a word of 3 letters or fewer longer than 1.0 s (aligner absorbed a pause or noise), and clips with a pause between words longer than 3.0 s (untranscribed speech).

## Alignment

- MFA 3.4.5 from conda-forge (kaldi 5.5.1172, kalpy 0.10.6), installed in its own pixi environment outside this project, with `MFA_ROOT_DIR` pointing at a private directory. Models are the latest MFA releases at download time (2026-12-01).
- `pt`: acoustic `portuguese_mfa` (v2.0.0a), dictionary `portuguese_brazil_mfa` (v2.0.0a), G2P `portuguese_brazil_mfa` (v2.0.0a).
- `es`: acoustic `spanish_mfa` (v3.3.0), dictionary `spanish_latin_america_mfa` (v3.3.0) plus the 11 out-of-vocabulary entries below, G2P `spanish_latin_america_mfa` (v3.3.0).
- `en`: acoustic `english_mfa` (v3.1.0), dictionary `english_us_mfa` (v3.1.0), G2P `english_us_mfa` (v3.0.0).
- Each clip is its own speaker (one subdirectory per clip) so speaker adaptation is per clip. The `.lab` file given to MFA is the raw transcript with `(` and `)` removed, because MFA otherwise drops parenthesised text as a `[bracketed]` token although it is spoken.
- OOV handling: `--g2p_model_path` generates pronunciations for words missing from the dictionary. The Spanish G2P model returns nothing for words with an acute accent, so those words got `spn`. Their pronunciations were generated with the same G2P model from the word with acute accents removed (`ñ`, `ü` kept), the two cases where that turns a stressed hiatus into a diphthong were corrected by hand (`demoraría`, `engreídos`), and the entries were appended to a copy of the dictionary (`<word>\t0.99\t0.1\t1.0\t1.0\t<phones>`, phones copied byte for byte from the model's symbol set):

```
ahorrará	a o r a ɾ a
bárbulas	b a ɾ β u l a s
demoraría	d̪ e m o ɾ a ɾ i a
egocéntricos	e ɣ o s ẽ n t̪ ɾ i k o s
endémico	ẽ n d̪ e m i k o
engreídos	ẽ ŋ ɡ ɾ e i ð o s
espécimen	e s p e s i m ẽ n
imagínese	i m a ç i n e s e
rótulo	r o t̪ u l o
térmico	t̪ e ɾ m i k o
undécimo	ũ n d̪ e s i m o
```

## Commands

```bash
# MFA in its own environment, outside the project
mkdir mfa && cd mfa && pixi init --channel conda-forge . && pixi add montreal-forced-aligner   # resolved to 3.4.5
export MFA_ROOT_DIR=$PWD/root
for m in english_mfa portuguese_mfa spanish_mfa; do pixi run mfa model download acoustic $m; done
for m in english_us_mfa portuguese_brazil_mfa spanish_latin_america_mfa; do pixi run mfa model download dictionary $m; pixi run mfa model download g2p $m; done

# FLEURS test split
hf download google/fleurs --repo-type dataset --local-dir fleurs data/pt_br/test.tsv data/es_419/test.tsv data/en_us/test.tsv data/pt_br/audio/test.tar.gz data/es_419/audio/test.tar.gz data/en_us/audio/test.tar.gz
tar -xzf fleurs/data/<config>/audio/test.tar.gz -C fleurs_x/<config>

# per candidate clip: corpus/<lang>/<clip_id>/<clip_id>.{wav,lab}
ffmpeg -i fleurs_x/<config>/test/<file>.wav -ac 1 -ar 16000 -c:a pcm_s16le -map_metadata -1 -fflags +bitexact corpus/<lang>/<clip_id>/<clip_id>.wav
printf '%s\n' "<raw transcript>" | tr -d '()' > corpus/<lang>/<clip_id>/<clip_id>.lab

# alignment (pt and en use the dictionary name directly; es uses the extended copy)
pixi run mfa align --clean --final_clean -j 12 --output_format json --g2p_model_path portuguese_brazil_mfa corpus/pt portuguese_brazil_mfa portuguese_mfa aligned/pt
pixi run mfa align --clean --final_clean -j 12 --output_format json --g2p_model_path spanish_latin_america_mfa corpus/es spanish_latin_america_mfa_plus_oov.dict spanish_mfa aligned/es
pixi run mfa align --clean --final_clean -j 12 --output_format json --g2p_model_path english_us_mfa corpus/en english_us_mfa english_mfa aligned/en

# Spanish OOV fix: words that came out as spn, accents stripped, through the G2P model
pixi run mfa g2p --clean spn_words_noacute.txt spanish_latin_america_mfa spn_noacute.dict
```

The `words` tier of each MFA JSON was then filtered and written out as described above. The selection and conversion helpers were throwaway scripts kept outside the project (this repository is Rust-only, see `docs/adr/0011-rust-only-codebase.md`).
