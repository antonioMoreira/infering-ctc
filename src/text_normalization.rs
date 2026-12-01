//! Transcript normalization and tokenization for the character-level omniASR vocabulary, keeping a map
//! from tokens back to the words of the original transcript.
//!
//! The vocabulary (`tokens.txt`) is lowercase, has no capital letters, keeps the apostrophe and the hyphen,
//! and separates words with a space token. Normalization therefore: splits the transcript on whitespace;
//! lowercases each word (Unicode NFC); drops punctuation and symbols except an apostrophe or hyphen between
//! two kept characters; replaces characters outside the vocabulary by their base letter when the base is in
//! it (NFD without combining marks), and drops them otherwise. Words left empty (pure punctuation) get no
//! tokens and no times.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// CTC blank token: omniASR uses `<s>` at index 0 as the blank (sherpa-onnx's `OfflineCtcGreedySearchDecoder`
/// with `blank_id = 0`).
pub const BLANK_TOKEN: &str = "<s>";

/// Token the model emits between words.
pub const WORD_SEPARATOR: &str = " ";

/// Punctuation kept when it sits between two kept characters ("d'água", "guarda-chuva").
const WORD_INTERNAL_PUNCTUATION: [char; 2] = ['\'', '-'];

/// Typographic apostrophes written as the vocabulary's ASCII apostrophe.
const APOSTROPHE_VARIANTS: [char; 3] = ['\u{2019}', '\u{2018}', '\u{02BC}'];

/// Token id type; the vocabulary has under 10k entries.
pub type TokenId = u32;

/// The model's token table.
#[derive(Debug, Clone)]
pub struct Vocabulary {
    tokens: Vec<String>,
    ids: HashMap<char, TokenId>,
    pub blank: TokenId,
    pub separator: TokenId,
}

impl Vocabulary {
    /// Parses `tokens.txt`: one `<token> <id>` per line, ids dense from 0. The token may itself be a space.
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut tokens = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let (token, id) = line.rsplit_once(' ').with_context(|| format!("tokens.txt line {}", line_no + 1))?;
            let id: usize = id.parse().with_context(|| format!("tokens.txt line {}: bad id", line_no + 1))?;
            if id != tokens.len() {
                bail!("tokens.txt line {}: id {id} is not dense", line_no + 1);
            }
            tokens.push(token.to_string());
        }
        let mut ids = HashMap::new();
        for (id, token) in tokens.iter().enumerate() {
            let mut chars = token.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                ids.insert(c, id as TokenId);
            }
        }
        let find = |t: &str| {
            tokens.iter().position(|x| x == t).map(|i| i as TokenId).with_context(|| format!("no {t:?} token"))
        };
        let blank = find(BLANK_TOKEN)?;
        let separator = find(WORD_SEPARATOR)?;
        Ok(Self { tokens, ids, blank, separator })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn token(&self, id: TokenId) -> &str {
        &self.tokens[id as usize]
    }

    pub fn id(&self, c: char) -> Option<TokenId> {
        self.ids.get(&c).copied()
    }

    /// Decodes token ids to text, without collapsing.
    pub fn decode(&self, ids: &[TokenId]) -> String {
        ids.iter().map(|&id| self.token(id)).collect()
    }
}

/// One whitespace-separated word of the original transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    /// The word as written in the transcript.
    pub text: String,
    /// Byte range of the word in the original transcript.
    pub byte_range: (usize, usize),
    /// Range of this word's tokens in `NormalizedTranscript::tokens` (empty if the word has no tokens).
    pub token_range: (usize, usize),
}

/// A transcript as the model's token sequence, with words separated by the separator token.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedTranscript {
    pub words: Vec<Word>,
    pub tokens: Vec<TokenId>,
    /// For each token, the index of its word, or `None` for separators.
    pub token_word: Vec<Option<usize>>,
    /// Characters dropped because no vocabulary token matched them.
    pub dropped_chars: Vec<char>,
}

impl NormalizedTranscript {
    /// The normalized text (what the model should say).
    pub fn text(&self, vocab: &Vocabulary) -> String {
        vocab.decode(&self.tokens)
    }
}

/// Normalizes `transcript` and tokenizes it with `vocab`.
pub fn normalize(transcript: &str, vocab: &Vocabulary) -> NormalizedTranscript {
    let mut out = NormalizedTranscript {
        words: Vec::new(),
        tokens: Vec::new(),
        token_word: Vec::new(),
        dropped_chars: Vec::new(),
    };
    for (start, text) in split_words(transcript) {
        let word_index = out.words.len();
        let ids = normalize_word(text, vocab, &mut out.dropped_chars);
        if !ids.is_empty() && !out.tokens.is_empty() {
            out.tokens.push(vocab.separator);
            out.token_word.push(None);
        }
        let first = out.tokens.len();
        out.token_word.extend(std::iter::repeat_n(Some(word_index), ids.len()));
        out.tokens.extend(ids);
        out.words.push(Word {
            text: text.to_string(),
            byte_range: (start, start + text.len()),
            token_range: (first, out.tokens.len()),
        });
    }
    out
}

/// Whitespace-separated words with their byte offsets.
fn split_words(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.split_whitespace().map(move |w| (w.as_ptr() as usize - text.as_ptr() as usize, w))
}

/// Token ids of one word after lowercasing, mapping and punctuation stripping.
fn normalize_word(word: &str, vocab: &Vocabulary, dropped: &mut Vec<char>) -> Vec<TokenId> {
    // Map each character to a token, or to `None` for punctuation candidates to decide afterwards.
    let mut mapped: Vec<(char, Option<TokenId>)> = Vec::new();
    let lower: String = word.nfc().flat_map(char::to_lowercase).collect();
    for c in lower.chars() {
        let c = if APOSTROPHE_VARIANTS.contains(&c) { '\'' } else { c };
        if WORD_INTERNAL_PUNCTUATION.contains(&c) {
            mapped.push((c, None));
        } else if !c.is_alphanumeric() {
            // Punctuation, symbols and marks are not spoken.
            continue;
        } else if let Some(id) = vocab.id(c) {
            mapped.push((c, Some(id)));
        } else {
            let base: String = c.nfd().filter(|&m| !is_combining_mark(m)).collect();
            let ids: Option<Vec<TokenId>> = base.chars().map(|b| vocab.id(b)).collect();
            match ids {
                Some(ids) if !ids.is_empty() => mapped.extend(base.chars().zip(ids.into_iter().map(Some))),
                _ => dropped.push(c),
            }
        }
    }
    // Keep word-internal punctuation only between two kept characters and if the vocabulary has it.
    let mut ids = Vec::with_capacity(mapped.len());
    for (i, &(c, id)) in mapped.iter().enumerate() {
        match id {
            Some(id) => ids.push(id),
            None => {
                let before = mapped[..i].iter().rev().find(|(_, id)| id.is_some()).is_some();
                let after = mapped[i + 1..].first().is_some_and(|(_, id)| id.is_some());
                if before
                    && after
                    && let Some(id) = vocab.id(c)
                {
                    ids.push(id);
                }
            }
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Vocabulary {
        let chars = ["<s>", "<pad>", "</s>", "<unk>", " ", "a", "b", "c", "d", "e", "o", "s", "'", "-", "ç", "1"];
        let text: String = chars.iter().enumerate().map(|(i, t)| format!("{t} {i}\n")).collect();
        Vocabulary::parse(&text).unwrap()
    }

    #[test]
    fn parses_space_token_and_blank() {
        let v = vocab();
        assert_eq!(v.blank, 0);
        assert_eq!(v.separator, 4);
        assert_eq!(v.id('a'), Some(5));
    }

    #[test]
    fn normalizes_case_punctuation_and_accents() {
        let v = vocab();
        let n = normalize("Abc, DÉ! — d'ab -x ç1", &v);
        assert_eq!(n.text(&v), "abc de d'ab ç1");
        assert_eq!(n.words.len(), 6);
        assert_eq!(n.words[2].text, "—");
        assert_eq!(n.words[2].token_range.0, n.words[2].token_range.1);
        assert_eq!(n.words[4].text, "-x");
        assert_eq!(n.dropped_chars, vec!['x']);
    }

    #[test]
    fn maps_tokens_back_to_words() {
        let v = vocab();
        let transcript = "Abc  de";
        let n = normalize(transcript, &v);
        assert_eq!(n.token_word, vec![Some(0), Some(0), Some(0), None, Some(1), Some(1)]);
        let (s, e) = n.words[1].byte_range;
        assert_eq!(&transcript[s..e], "de");
    }
}
