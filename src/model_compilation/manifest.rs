//! Pinned model files: sherpa-onnx's float32 exports of omniASR CTC 300M and 1B
//! ([ADR 0012](../../docs/adr/0012-published-onnx-exports.md)), each file with its URL, size and SHA-256.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Result, bail};

/// Hugging Face repository prefix shared by both exports.
const HF_PREFIX: &str = "https://huggingface.co/csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages";

/// Default directory for downloaded model files, relative to the repository root.
pub const DEFAULT_MODELS_DIR: &str = "models";

/// Name of the ONNX graph file in each export.
pub const ONNX_FILE: &str = "model.onnx";

/// Name of the vocabulary file in each export.
pub const TOKENS_FILE: &str = "tokens.txt";

/// Directory of the test audio shipped with each export.
pub const TEST_WAVS_DIR: &str = "test_wavs";

/// The candidate models ([ADR 0013](../../docs/adr/0013-omniasr-ctc-model-candidates.md)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ModelId {
    #[serde(rename = "omniasr-ctc-300m")]
    OmniAsrCtc300M,
    #[serde(rename = "omniasr-ctc-1b")]
    OmniAsrCtc1B,
}

impl ModelId {
    pub const ALL: [ModelId; 2] = [ModelId::OmniAsrCtc300M, ModelId::OmniAsrCtc1B];

    pub fn name(self) -> &'static str {
        match self {
            ModelId::OmniAsrCtc300M => "omniasr-ctc-300m",
            ModelId::OmniAsrCtc1B => "omniasr-ctc-1b",
        }
    }

    fn repo(self) -> String {
        let size = match self {
            ModelId::OmniAsrCtc300M => "300M",
            ModelId::OmniAsrCtc1B => "1B",
        };
        format!("{HF_PREFIX}-{size}-ctc-2025-11-12/resolve/main")
    }

    /// The files of this model's export.
    pub fn files(self) -> Vec<ModelFile> {
        let mut files = match self {
            ModelId::OmniAsrCtc300M => vec![ModelFile::new(
                ONNX_FILE,
                1_302_628_362,
                "25f6faecf3f541626e6d3b793103d9544c2f52b0f4f40373b4e2720ac3ff77d5",
            )],
            ModelId::OmniAsrCtc1B => vec![
                ModelFile::new(
                    ONNX_FILE,
                    1_417_765,
                    "49465dc6dbf82b86a8025f8b45d7be34d43d63944cb0ed022e45ff212d30d306",
                ),
                // External weights of the 1B graph (over protobuf's 2 GB limit).
                ModelFile::new(
                    "model.weights",
                    3_900_260_688,
                    "d0954ba0b14d84b68b375989b56c00f1c86390d585a54bfddac77465adca1afd",
                ),
            ],
        };
        files.push(ModelFile::new(
            TOKENS_FILE,
            86_423,
            "a7a044c52cb29cbe8b0dc1953e92cefd4ca16b0ed968177b6beab21f9a7d0b31",
        ));
        files.extend(TEST_WAVS.iter().map(|&(name, bytes, sha)| ModelFile::new(name, bytes, sha)));
        let repo = self.repo();
        for f in &mut files {
            f.url = format!("{repo}/{}", f.path);
        }
        files
    }

    pub fn dir(self, models_dir: &Path) -> PathBuf {
        models_dir.join(self.name())
    }

    pub fn onnx_path(self, models_dir: &Path) -> PathBuf {
        self.dir(models_dir).join(ONNX_FILE)
    }

    pub fn tokens_path(self, models_dir: &Path) -> PathBuf {
        self.dir(models_dir).join(TOKENS_FILE)
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for ModelId {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match ModelId::ALL.into_iter().find(|m| m.name() == s) {
            Some(m) => Ok(m),
            None => bail!("unknown model {s:?}; expected one of {:?}", ModelId::ALL.map(ModelId::name)),
        }
    }
}

/// Test audio shipped with both exports (identical files): path, size and SHA-256.
const TEST_WAVS: [(&str, u64, &str); 4] = [
    ("test_wavs/de.wav", 121_388, "36d3c4845b9808a1656a2a2e92d884590e2db94389e6fe559643291ae0cd3710"),
    ("test_wavs/en.wav", 184_608, "148b936b43ce7c546a866e64da059f0458aee2d65e617f16e9d94f06e8d99ed6"),
    ("test_wavs/es.wav", 235_052, "49fd2cfa4b62db7068143c582b35de9d31ec2733495ece3611105131d21de06c"),
    ("test_wavs/fr.wav", 219_180, "b59be4349b92d344fb903677165eaf4694025d1ab119c608726ecbcb3164b528"),
];

/// Expected transcripts of the shipped test audio. Only the English one is documented (sherpa-onnx's
/// omnilingual ASR model page); the others are checked by reading the greedy output.
pub const TEST_WAV_TRANSCRIPTS: [(&str, &str); 1] =
    [("test_wavs/en.wav", "ask not what your country can do for you ask what you can do for your country")];

/// One pinned file.
#[derive(Debug, Clone)]
pub struct ModelFile {
    /// Path relative to the model directory.
    pub path: &'static str,
    pub url: String,
    pub bytes: u64,
    pub sha256: &'static str,
}

impl ModelFile {
    fn new(path: &'static str, bytes: u64, sha256: &'static str) -> Self {
        Self { path, url: String::new(), bytes, sha256 }
    }
}
