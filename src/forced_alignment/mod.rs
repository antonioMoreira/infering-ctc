//! CTC forced alignment on the CPU: log-softmax over the vocabulary, gathering of the transcript's tokens,
//! Viterbi over the CTC trellis, and token and word times. This is the reference the GPU kernels are
//! checked against. [`gpu`] runs the same steps as cuTile Rust kernels.

pub mod gpu;

use crate::acoustic_model::{FRAME_SECONDS, Logits};
use crate::text_normalization::{NormalizedTranscript, TokenId};

/// Why a transcript cannot be aligned to the audio.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AlignmentError {
    /// CTC needs one frame per token plus one blank frame between equal adjacent tokens.
    #[error("too few frames: {frames} frames for {required} required (tokens plus repeats)")]
    TooFewFrames { frames: usize, required: usize },
    #[error("the transcript has no alignable tokens")]
    EmptyTranscript,
}

/// Predecessor of a trellis state on the best path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Step {
    /// Same state at the previous frame.
    Stay = 0,
    /// Previous state (blank to token, token to blank, or token to the next token through no blank).
    Advance = 1,
    /// Skips the blank between two different tokens.
    Skip = 2,
}

/// One aligned token.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenSpan {
    pub token: TokenId,
    /// First frame of the token.
    pub start_frame: usize,
    /// One past the last frame of the token.
    pub end_frame: usize,
    /// Mean log-probability of the token over its frames.
    pub mean_log_prob: f32,
}

/// One aligned word of the original transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct WordSpan {
    /// Index into `NormalizedTranscript::words`.
    pub word: usize,
    pub start_seconds: f64,
    pub end_seconds: f64,
    /// Geometric mean of the word's token probabilities, in [0, 1].
    pub score: f32,
}

/// Result of aligning one transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct Alignment {
    /// One span per token of `NormalizedTranscript::tokens`, separators included.
    pub tokens: Vec<TokenSpan>,
    /// One span per word that has tokens.
    pub words: Vec<WordSpan>,
    /// Log-probability of the best path.
    pub path_log_prob: f32,
}

/// Minimum number of frames to align `tokens`: one per token plus one blank between equal neighbours.
pub fn required_frames(tokens: &[TokenId]) -> usize {
    tokens.len() + tokens.windows(2).filter(|w| w[0] == w[1]).count()
}

/// Log-softmax of each frame of `logits`, in place.
pub fn log_softmax_in_place(logits: &mut Logits) {
    for row in logits.data.chunks_exact_mut(logits.vocab_size) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&x| (x - max).exp()).sum();
        let log_z = max + sum.ln();
        for x in row.iter_mut() {
            *x -= log_z;
        }
    }
}

/// Emission log-probabilities restricted to the transcript: `[num_frames, tokens.len() + 1]`, column 0 is
/// the blank and column `j + 1` is token `j`. Computes the log-softmax per frame without materializing it.
pub fn gather_emissions(logits: &Logits, tokens: &[TokenId], blank: TokenId) -> Vec<f32> {
    let width = tokens.len() + 1;
    let mut out = vec![0.0f32; logits.num_frames * width];
    for (t, row) in out.chunks_exact_mut(width).enumerate() {
        let frame = logits.frame(t);
        let max = frame.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_z = max + frame.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
        row[0] = frame[blank as usize] - log_z;
        for (dst, &tok) in row[1..].iter_mut().zip(tokens) {
            *dst = frame[tok as usize] - log_z;
        }
    }
    out
}

/// Viterbi forced alignment of `tokens` over gathered emissions (see `gather_emissions`).
///
/// The trellis has `2 * tokens.len() + 1` states: even states are blanks, odd state `2j + 1` is token `j`.
/// The path starts in the first blank or the first token and ends in the last token or the final blank.
pub fn viterbi(emissions: &[f32], num_frames: usize, tokens: &[TokenId]) -> Result<(Vec<usize>, f32), AlignmentError> {
    if tokens.is_empty() {
        return Err(AlignmentError::EmptyTranscript);
    }
    let required = required_frames(tokens);
    if num_frames < required {
        return Err(AlignmentError::TooFewFrames { frames: num_frames, required });
    }
    let width = tokens.len() + 1;
    let states = 2 * tokens.len() + 1;
    let emit = |t: usize, s: usize| emissions[t * width + state_column(s)];
    // A state can skip its predecessor blank only if it is a token different from the previous token.
    let can_skip = |s: usize| s % 2 == 1 && s >= 3 && tokens[s / 2] != tokens[s / 2 - 1];

    let mut prev = vec![f32::NEG_INFINITY; states];
    let mut cur = vec![f32::NEG_INFINITY; states];
    let mut back = vec![Step::Stay; num_frames * states];
    prev[0] = emit(0, 0);
    prev[1] = emit(0, 1);
    for t in 1..num_frames {
        for s in 0..states {
            let mut best = prev[s];
            let mut step = Step::Stay;
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                step = Step::Advance;
            }
            if can_skip(s) && prev[s - 2] > best {
                best = prev[s - 2];
                step = Step::Skip;
            }
            cur[s] = if best == f32::NEG_INFINITY { best } else { best + emit(t, s) };
            back[t * states + s] = step;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let (mut s, score) = if prev[states - 1] >= prev[states - 2] {
        (states - 1, prev[states - 1])
    } else {
        (states - 2, prev[states - 2])
    };
    let mut path = vec![0usize; num_frames];
    for t in (0..num_frames).rev() {
        path[t] = s;
        s -= back[t * states + s] as usize;
    }
    Ok((path, score))
}

/// Aligns a normalized transcript to logits: log-softmax, gather, Viterbi, then token and word spans.
pub fn align(logits: &Logits, transcript: &NormalizedTranscript, blank: TokenId) -> Result<Alignment, AlignmentError> {
    let emissions = gather_emissions(logits, &transcript.tokens, blank);
    align_emissions(&emissions, logits.num_frames, transcript)
}

/// The steps of `align` after gathering, shared with GPU gathering.
pub fn align_emissions(
    emissions: &[f32],
    num_frames: usize,
    transcript: &NormalizedTranscript,
) -> Result<Alignment, AlignmentError> {
    let tokens = &transcript.tokens;
    let (path, path_log_prob) = viterbi(emissions, num_frames, tokens)?;
    let width = tokens.len() + 1;
    let frame_log_probs: Vec<f32> =
        path.iter().enumerate().map(|(t, &s)| emissions[t * width + state_column(s)]).collect();
    Ok(alignment_from_path(&path, &frame_log_probs, path_log_prob, transcript))
}

/// Column of trellis state `s` in the gathered emissions: 0 for blanks, `j + 1` for token `j`.
pub fn state_column(s: usize) -> usize {
    if s % 2 == 1 { s.div_ceil(2) } else { 0 }
}

/// Token and word spans from a Viterbi path (state per frame) and the emission log-probability of the path
/// at each frame. Shared by the CPU and GPU aligners.
pub fn alignment_from_path(
    path: &[usize],
    frame_log_probs: &[f32],
    path_log_prob: f32,
    transcript: &NormalizedTranscript,
) -> Alignment {
    let mut spans: Vec<TokenSpan> = transcript
        .tokens
        .iter()
        .map(|&token| TokenSpan { token, start_frame: usize::MAX, end_frame: 0, mean_log_prob: 0.0 })
        .collect();
    for (t, (&s, &lp)) in path.iter().zip(frame_log_probs).enumerate() {
        if s % 2 == 1 {
            let span = &mut spans[s / 2];
            span.start_frame = span.start_frame.min(t);
            span.end_frame = t + 1;
            span.mean_log_prob += lp;
        }
    }
    for span in &mut spans {
        span.mean_log_prob /= (span.end_frame - span.start_frame) as f32;
    }
    let words = transcript
        .words
        .iter()
        .enumerate()
        .filter(|(_, w)| w.token_range.0 < w.token_range.1)
        .map(|(i, w)| {
            let span = &spans[w.token_range.0..w.token_range.1];
            let mean = span.iter().map(|s| s.mean_log_prob).sum::<f32>() / span.len() as f32;
            WordSpan {
                word: i,
                start_seconds: span[0].start_frame as f64 * FRAME_SECONDS,
                end_seconds: span[span.len() - 1].end_frame as f64 * FRAME_SECONDS,
                score: mean.exp(),
            }
        })
        .collect();
    Alignment { tokens: spans, words, path_log_prob }
}

/// Greedy CTC decoding: best token per frame, repeats collapsed, blanks removed.
pub fn greedy_decode(logits: &Logits, blank: TokenId) -> Vec<TokenId> {
    let mut out = Vec::new();
    let mut last = None;
    for t in 0..logits.num_frames {
        let frame = logits.frame(t);
        let best =
            frame.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
                as TokenId;
        if Some(best) != last && best != blank {
            out.push(best);
        }
        last = Some(best);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_normalization::{Vocabulary, normalize};

    /// Builds logits where each frame strongly prefers one token.
    fn peaked(frames: &[TokenId], vocab: usize) -> Logits {
        let mut data = vec![0.0; frames.len() * vocab];
        for (t, &k) in frames.iter().enumerate() {
            data[t * vocab + k as usize] = 10.0;
        }
        Logits { num_frames: frames.len(), vocab_size: vocab, data }
    }

    fn vocab() -> Vocabulary {
        let chars = ["<s>", "<pad>", "</s>", "<unk>", " ", "a", "b", "l"];
        let text: String = chars.iter().enumerate().map(|(i, t)| format!("{t} {i}\n")).collect();
        Vocabulary::parse(&text).unwrap()
    }

    #[test]
    fn aligns_peaked_frames() {
        let v = vocab();
        let n = normalize("ab ball", &v);
        // frames: _ a a b _ ' ' b a l _ l _
        let frames = [0, 5, 5, 6, 0, 4, 6, 5, 7, 0, 7, 0];
        let logits = peaked(&frames, v.len());
        let a = align(&logits, &n, v.blank).unwrap();
        let spans: Vec<(usize, usize)> = a.tokens.iter().map(|s| (s.start_frame, s.end_frame)).collect();
        assert_eq!(spans, vec![(1, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9), (10, 11)]);
        assert_eq!(a.words.len(), 2);
        assert!((a.words[1].start_seconds - 6.0 * FRAME_SECONDS).abs() < 1e-9);
        assert!((a.words[1].end_seconds - 11.0 * FRAME_SECONDS).abs() < 1e-9);
        assert!(a.words[0].score > 0.99);
    }

    #[test]
    fn repeated_tokens_need_a_blank() {
        let v = vocab();
        let n = normalize("ll", &v);
        assert_eq!(required_frames(&n.tokens), 3);
        let logits = peaked(&[7, 7], v.len());
        assert_eq!(align(&logits, &n, v.blank), Err(AlignmentError::TooFewFrames { frames: 2, required: 3 }));
        let logits = peaked(&[7, 0, 7], v.len());
        assert!(align(&logits, &n, v.blank).is_ok());
    }

    #[test]
    fn greedy_collapses_and_drops_blanks() {
        let logits = peaked(&[0, 5, 5, 0, 5, 6, 6], 8);
        assert_eq!(greedy_decode(&logits, 0), vec![5, 5, 6]);
    }

    #[test]
    fn gather_matches_full_log_softmax() {
        let mut logits = Logits { num_frames: 2, vocab_size: 3, data: vec![1.0, 2.0, 3.0, -1.0, 0.5, 0.0] };
        let g = gather_emissions(&logits, &[2, 1], 0);
        log_softmax_in_place(&mut logits);
        let expected = [logits.data[0], logits.data[2], logits.data[1], logits.data[3], logits.data[5], logits.data[4]];
        for (a, b) in g.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
