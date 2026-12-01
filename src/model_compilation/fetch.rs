//! Downloads the pinned model files and verifies their size and SHA-256.

use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use super::manifest::{ModelFile, ModelId};

/// Read buffer for hashing and downloading: 8 MiB keeps syscalls few on multi-GB files.
const IO_BUFFER_BYTES: usize = 8 << 20;

/// Downloads progress is logged every this many bytes (1 GiB).
const PROGRESS_STEP_BYTES: u64 = 1 << 30;

/// SHA-256 of a file, hex-encoded.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut reader = BufReader::with_capacity(IO_BUFFER_BYTES, File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_BUFFER_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Whether `path` exists with the expected size and hash.
pub fn verify(path: &Path, file: &ModelFile) -> Result<bool> {
    match fs::metadata(path) {
        Ok(meta) if meta.len() == file.bytes => Ok(sha256_file(path)? == file.sha256),
        Ok(_) => Ok(false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Downloads every file of `model` that is missing or does not verify, then verifies it.
pub fn fetch_model(model: ModelId, models_dir: &Path) -> Result<()> {
    let dir = model.dir(models_dir);
    for file in model.files() {
        let path = dir.join(file.path);
        if verify(&path, &file)? {
            tracing::info!(%model, file = file.path, "verified");
            continue;
        }
        tracing::info!(%model, file = file.path, url = %file.url, bytes = file.bytes, "downloading");
        download(&file.url, &path)?;
        if !verify(&path, &file)? {
            bail!("{} does not match its pinned size {} and SHA-256 {}", path.display(), file.bytes, file.sha256);
        }
        tracing::info!(%model, file = file.path, "downloaded and verified");
    }
    Ok(())
}

/// Streams `url` to `dest` through a temporary `.part` file.
fn download(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let part = dest.with_extension("part");
    let response = ureq::get(url).call().with_context(|| format!("GET {url}"))?;
    let mut reader = response.into_body().into_reader();
    let mut out = File::create(&part)?;
    let mut buf = vec![0u8; IO_BUFFER_BYTES];
    let mut total = 0u64;
    let mut next_report = PROGRESS_STEP_BYTES;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        total += n as u64;
        if total >= next_report {
            tracing::info!(bytes = total, "download progress");
            next_report += PROGRESS_STEP_BYTES;
        }
    }
    out.sync_all()?;
    fs::rename(&part, dest)?;
    Ok(())
}
