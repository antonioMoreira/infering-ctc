//! Scoring: word-boundary error against reference word timings, and character error rate of greedy CTC
//! output as a sanity check of the model export.
//!
//! The evaluation set lives in `data/eval/<lang>/<clip>.{wav,txt,words.tsv}` with `data/eval/manifest.tsv`
//! (see `data/eval/README.md` for how it was built). Reference words come from a different tokenizer (the
//! aligner that produced them), so hypothesis and reference words are paired by an edit-distance alignment
//! of their normalized forms and only identical pairs are scored.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use unicode_normalization::UnicodeNormalization;

/// Default evaluation set directory, relative to the repository root.
pub const DEFAULT_EVAL_DIR: &str = "data/eval";

/// Name of the evaluation set's clip list.
pub const MANIFEST_FILE: &str = "manifest.tsv";

/// Percent per unit share, for reporting.
pub const PERCENT: f64 = 100.0;

/// Index in `TOLERANCES_SECONDS` of the 50 ms tolerance used as the headline accuracy figure.
pub const HEADLINE_TOLERANCE: usize = 1;

/// Tolerances reported as "share of boundaries within", in seconds: one frame (20 ms), 50 ms (a common
/// forced-alignment benchmark threshold) and 100 ms.
pub const TOLERANCES_SECONDS: [f64; 3] = [0.02, 0.05, 0.1];

/// One clip of the evaluation set.
#[derive(Debug, Clone)]
pub struct Clip {
    pub lang: String,
    pub id: String,
    pub wav: PathBuf,
    pub transcript: String,
    pub reference: Vec<RefWord>,
}

/// A reference word with its time span.
#[derive(Debug, Clone, PartialEq)]
pub struct RefWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Loads every clip listed in `<dir>/manifest.tsv`, optionally only one language.
pub fn load_clips(dir: &Path, lang: Option<&str>) -> Result<Vec<Clip>> {
    let manifest_path = dir.join(MANIFEST_FILE);
    let manifest =
        fs::read_to_string(&manifest_path).with_context(|| format!("reading {}", manifest_path.display()))?;
    let mut clips = Vec::new();
    for line in manifest.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let mut fields = line.split('\t');
        let (Some(l), Some(id)) = (fields.next(), fields.next()) else { bail!("bad manifest line {line:?}") };
        if lang.is_some_and(|want| want != l) {
            continue;
        }
        let base = dir.join(l).join(id);
        let transcript = fs::read_to_string(base.with_extension("txt"))?.trim().to_string();
        let reference = parse_words_tsv(&fs::read_to_string(base.with_extension("words.tsv"))?)?;
        clips.push(Clip {
            lang: l.to_string(),
            id: id.to_string(),
            wav: base.with_extension("wav"),
            transcript,
            reference,
        });
    }
    Ok(clips)
}

/// Parses `word<TAB>start<TAB>end` lines.
pub fn parse_words_tsv(text: &str) -> Result<Vec<RefWord>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            let [w, s, e] = f[..] else { bail!("bad words.tsv line {l:?}") };
            Ok(RefWord { text: w.to_string(), start: s.parse()?, end: e.parse()? })
        })
        .collect()
}

/// Lowercase letters and digits only, for pairing words from different tokenizers.
pub fn match_key(word: &str) -> String {
    word.nfc().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).collect()
}

/// Pairs equal items of two sequences with a minimum edit-distance alignment; returns index pairs.
pub fn pair_sequences<T: PartialEq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let mut d = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let sub = d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = sub.min(d[i - 1][j] + 1).min(d[i][j - 1] + 1);
        }
    }
    let (mut i, mut j) = (n, m);
    let mut pairs = Vec::new();
    while i > 0 && j > 0 {
        let sub = d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]);
        if d[i][j] == sub {
            if a[i - 1] == b[j - 1] {
                pairs.push((i - 1, j - 1));
            }
            i -= 1;
            j -= 1;
        } else if d[i][j] == d[i - 1][j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    pairs.reverse();
    pairs
}

/// Levenshtein distance between two sequences.
pub fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// A hypothesis word with times, from the aligner.
#[derive(Debug, Clone)]
pub struct HypWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Boundary errors of one clip: signed start and end differences (hypothesis minus reference) of matched
/// words, in seconds.
#[derive(Debug, Clone, Default)]
pub struct BoundaryErrors {
    pub start: Vec<f64>,
    pub end: Vec<f64>,
    /// Reference words without an identical hypothesis word.
    pub unmatched: usize,
    pub reference_words: usize,
}

impl BoundaryErrors {
    pub fn extend(&mut self, other: &BoundaryErrors) {
        self.start.extend(&other.start);
        self.end.extend(&other.end);
        self.unmatched += other.unmatched;
        self.reference_words += other.reference_words;
    }

    /// Absolute start and end errors together.
    pub fn all(&self) -> Vec<f64> {
        self.start.iter().chain(&self.end).map(|e| e.abs()).collect()
    }

    /// Mean signed start and end errors in seconds: a constant offset shows up here.
    pub fn bias(&self) -> (f64, f64) {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        (mean(&self.start), mean(&self.end))
    }
}

/// Compares hypothesis words with reference words.
pub fn boundary_errors(hyp: &[HypWord], reference: &[RefWord]) -> BoundaryErrors {
    let hk: Vec<String> = hyp.iter().map(|w| match_key(&w.text)).collect();
    let rk: Vec<String> = reference.iter().map(|w| match_key(&w.text)).collect();
    let pairs = pair_sequences(&hk, &rk);
    let mut out = BoundaryErrors { reference_words: reference.len(), ..Default::default() };
    for &(h, r) in &pairs {
        out.start.push(hyp[h].start - reference[r].start);
        out.end.push(hyp[h].end - reference[r].end);
    }
    out.unmatched = reference.len() - pairs.len();
    out
}

/// Summary statistics of absolute errors.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ErrorStats {
    pub count: usize,
    pub mean_ms: f64,
    pub median_ms: f64,
    pub p90_ms: f64,
    /// Share of errors within each of `TOLERANCES_SECONDS`.
    pub within: Vec<(f64, f64)>,
}

/// Percentile of 90% for error summaries.
const P90: f64 = 0.9;
/// Percentile of 50% (median).
const P50: f64 = 0.5;
/// Milliseconds per second.
pub const MS_PER_SECOND: f64 = 1000.0;

pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx]
}

pub fn error_stats(errors: &[f64]) -> ErrorStats {
    let mut sorted = errors.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len().max(1) as f64;
    ErrorStats {
        count: sorted.len(),
        mean_ms: sorted.iter().sum::<f64>() / n * MS_PER_SECOND,
        median_ms: percentile(&sorted, P50) * MS_PER_SECOND,
        p90_ms: percentile(&sorted, P90) * MS_PER_SECOND,
        within: TOLERANCES_SECONDS
            .iter()
            .map(|&t| (t, sorted.iter().filter(|&&e| e <= t).count() as f64 / n))
            .collect(),
    }
}

/// Character error rate counts: edits and reference length.
pub fn char_errors(hyp: &str, reference: &str) -> (usize, usize) {
    let h: Vec<char> = hyp.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect();
    let r: Vec<char> = reference.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect();
    (edit_distance(&h, &r), r.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_words_across_tokenizers() {
        let hyp = ["Olá,", "mundo", "guarda-chuva"].map(match_key);
        let reference = ["olá", "mundo", "guarda", "chuva"].map(match_key);
        assert_eq!(pair_sequences(&hyp, &reference), vec![(0, 0), (1, 1)]);
    }

    #[test]
    fn boundary_errors_of_matched_words() {
        let hyp = vec![
            HypWord { text: "a".into(), start: 0.10, end: 0.30 },
            HypWord { text: "b".into(), start: 0.40, end: 0.60 },
        ];
        let reference = vec![
            RefWord { text: "a".into(), start: 0.12, end: 0.30 },
            RefWord { text: "c".into(), start: 0.4, end: 0.6 },
        ];
        let e = boundary_errors(&hyp, &reference);
        assert_eq!(e.start.len(), 1);
        assert!((e.start[0] + 0.02).abs() < 1e-9);
        assert_eq!(e.unmatched, 1);
    }

    #[test]
    fn char_error_counts() {
        assert_eq!(char_errors("abc  d", "abd d"), (1, 5));
    }
}
