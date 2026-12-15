//! `cheapspr models download`: fetch the Parakeet ONNX model and ONNX Runtime (checksummed).

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};

use crate::config::{data_dir, Config};

const HF_REPO: &str = "istupakov/parakeet-tdt-0.6b-v3-onnx";
const HF_REV: &str = "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce";

const PARAKEET_FILES: &[(&str, &str)] = &[
    ("config.json", "666903c76b9798caf2c210afd4f6cd60b08a8dbf9800ec8d7a3bc0d2148ac466"),
    ("vocab.txt", "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    ("nemo128.onnx", "a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f"),
    ("decoder_joint-model.int8.onnx", "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70"),
    ("encoder-model.int8.onnx", "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09"),
];

const ORT_VERSION: &str = "1.32.0";
const ORT_X64_SHA256: &str = "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503";
const ORT_AARCH64_SHA256: &str = "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939";

fn sha256_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

async fn download(http: &reqwest::Client, url: &str, dest: &Path, sha256: &str) -> Result<()> {
    if dest.exists() && sha256_file(dest)? == sha256 {
        eprintln!("  ✓ {} (already present)", dest.file_name().unwrap().to_string_lossy());
        return Ok(());
    }
    let resp = http.get(url).send().await.with_context(|| format!("GET {url}"))?;
    if !resp.status().is_success() {
        bail!("GET {url}: {}", resp.status());
    }
    let total = resp.content_length();
    let tmp = dest.with_extension("part");
    let mut file = std::fs::File::create(&tmp)?;
    let mut hasher = Sha256::new();
    let mut done: u64 = 0;
    let mut last_print = 0u64;
    let mut stream = resp.bytes_stream();
    let name = dest.file_name().unwrap().to_string_lossy().to_string();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk)?;
        hasher.update(&chunk);
        done += chunk.len() as u64;
        if done - last_print > 8 * 1024 * 1024 {
            last_print = done;
            match total {
                Some(t) => eprint!("\r  ↓ {name}: {} / {} MB", done >> 20, t >> 20),
                None => eprint!("\r  ↓ {name}: {} MB", done >> 20),
            }
        }
    }
    file.flush()?;
    drop(file);
    let got = hex::encode(hasher.finalize());
    if got != sha256 {
        std::fs::remove_file(&tmp).ok();
        bail!("checksum mismatch for {name}: expected {sha256}, got {got}");
    }
    std::fs::rename(&tmp, dest)?;
    eprintln!("\r  ✓ {name} ({} MB)            ", done >> 20);
    Ok(())
}

pub async fn download_parakeet(cfg: &Config, http: &reqwest::Client) -> Result<PathBuf> {
    let dir = cfg.parakeet_model_dir();
    std::fs::create_dir_all(&dir)?;
    eprintln!("Parakeet TDT 0.6b v3 (int8, ~670 MB) → {}", dir.display());
    for (name, sha) in PARAKEET_FILES {
        let url = format!("https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{name}");
        download(http, &url, &dir.join(name), sha).await?;
    }
    Ok(dir)
}

pub async fn download_onnxruntime(http: &reqwest::Client) -> Result<PathBuf> {
    let (arch, sha) = match std::env::consts::ARCH {
        "x86_64" => ("x64", ORT_X64_SHA256),
        "aarch64" => ("aarch64", ORT_AARCH64_SHA256),
        other => bail!("no prebuilt ONNX Runtime for {other}; install libonnxruntime and set asr.parakeet.onnxruntime"),
    };
    let name = format!("onnxruntime-linux-{arch}-{ORT_VERSION}");
    let lib_dir = data_dir().join("lib");
    let so = lib_dir.join(&name).join("lib").join("libonnxruntime.so");
    if so.exists() {
        eprintln!("  ✓ ONNX Runtime {ORT_VERSION} (already present)");
        return Ok(so);
    }
    std::fs::create_dir_all(&lib_dir)?;
    eprintln!("ONNX Runtime {ORT_VERSION} (~13 MB) → {}", lib_dir.display());
    let url = format!("https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/{name}.tgz");
    let tgz = lib_dir.join(format!("{name}.tgz"));
    download(http, &url, &tgz, sha).await?;
    let status = std::process::Command::new("tar")
        .arg("xzf")
        .arg(&tgz)
        .arg("-C")
        .arg(&lib_dir)
        .status()
        .context("running tar")?;
    if !status.success() {
        bail!("extracting {} failed", tgz.display());
    }
    std::fs::remove_file(&tgz).ok();
    if !so.exists() {
        return Err(anyhow!("{} not found after extraction", so.display()));
    }
    Ok(so)
}
