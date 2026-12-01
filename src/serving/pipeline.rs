//! The per-request steps around the encoder, shared by the server and the evaluation tools: validate and
//! normalize the waveform and the transcript before the encoder, align and map times back to the original
//! words after it.

use crate::acoustic_frontend::normalize_waveform;
use crate::acoustic_model::{FRAME_SECONDS, Logits, MAX_AUDIO_SAMPLES, RECEPTIVE_FIELD_SAMPLES, num_frames};
use crate::forced_alignment::{self, AlignmentError, required_frames};
use crate::text_normalization::{NormalizedTranscript, TokenId, Vocabulary, normalize};

/// Why a request cannot be served.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RequestError {
    #[error("audio too short: {samples} samples, at least {RECEPTIVE_FIELD_SAMPLES} needed")]
    AudioTooShort { samples: usize },
    #[error("audio too long: {samples} samples, at most {MAX_AUDIO_SAMPLES}")]
    AudioTooLong { samples: usize },
    #[error(transparent)]
    Alignment(#[from] AlignmentError),
}

/// A request ready for the encoder.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Zero-mean, unit-variance waveform.
    pub waveform: Vec<f32>,
    pub transcript: NormalizedTranscript,
}

/// One word of the original transcript with its times.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlignedWord {
    pub text: String,
    /// Byte range in the original transcript.
    pub byte_start: usize,
    pub byte_end: usize,
    /// `None` for words without spoken tokens (pure punctuation).
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub score: Option<f32>,
}

/// One aligned token.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlignedToken {
    pub token: String,
    pub start: f64,
    pub end: f64,
    /// Index of the word in `AlignedWord`s, `None` for word separators.
    pub word: Option<usize>,
}

/// Full result for one request.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlignmentResult {
    pub words: Vec<AlignedWord>,
    pub tokens: Vec<AlignedToken>,
    pub num_frames: usize,
    pub path_log_prob: f32,
}

/// Validates the audio length, normalizes the waveform and the transcript, and checks that the transcript
/// fits in the frames the audio will produce.
pub fn prepare(mut samples: Vec<f32>, transcript: &str, vocab: &Vocabulary) -> Result<Prepared, RequestError> {
    if samples.len() < RECEPTIVE_FIELD_SAMPLES {
        return Err(RequestError::AudioTooShort { samples: samples.len() });
    }
    if samples.len() > MAX_AUDIO_SAMPLES {
        return Err(RequestError::AudioTooLong { samples: samples.len() });
    }
    let transcript = normalize(transcript, vocab);
    if transcript.tokens.is_empty() {
        return Err(AlignmentError::EmptyTranscript.into());
    }
    let frames = num_frames(samples.len());
    let required = required_frames(&transcript.tokens);
    if frames < required {
        return Err(AlignmentError::TooFewFrames { frames, required }.into());
    }
    normalize_waveform(&mut samples);
    Ok(Prepared { waveform: samples, transcript })
}

/// Aligns the encoder output of a prepared request and maps times back to the original words.
pub fn finish(logits: &Logits, prepared: &Prepared, vocab: &Vocabulary) -> Result<AlignmentResult, RequestError> {
    let alignment = forced_alignment::align(logits, &prepared.transcript, vocab.blank)?;
    Ok(to_result(&alignment, &prepared.transcript, vocab, logits.num_frames))
}

/// Builds the result from an alignment (shared with GPU alignment).
pub fn to_result(
    alignment: &forced_alignment::Alignment,
    transcript: &NormalizedTranscript,
    vocab: &Vocabulary,
    num_frames: usize,
) -> AlignmentResult {
    let mut words: Vec<AlignedWord> = transcript
        .words
        .iter()
        .map(|w| AlignedWord {
            text: w.text.clone(),
            byte_start: w.byte_range.0,
            byte_end: w.byte_range.1,
            start: None,
            end: None,
            score: None,
        })
        .collect();
    for span in &alignment.words {
        let w = &mut words[span.word];
        w.start = Some(span.start_seconds);
        w.end = Some(span.end_seconds);
        w.score = Some(span.score);
    }
    let tokens = alignment
        .tokens
        .iter()
        .zip(&transcript.token_word)
        .map(|(span, &word)| AlignedToken {
            token: vocab.token(span.token as TokenId).to_string(),
            start: span.start_frame as f64 * FRAME_SECONDS,
            end: span.end_frame as f64 * FRAME_SECONDS,
            word,
        })
        .collect();
    AlignmentResult { words, tokens, num_frames, path_log_prob: alignment.path_log_prob }
}
