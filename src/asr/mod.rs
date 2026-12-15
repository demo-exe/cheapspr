//! Stage 1: speech recognition backends.

pub mod openai;
pub mod parakeet;

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use tokio::sync::Mutex;

use crate::audio::Audio;
use crate::config::Config;

#[derive(Debug, Clone)]
pub struct AsrOutput {
    pub text: String,
    pub backend: String,
    pub elapsed_ms: u64,
}

/// Lazily loaded local Parakeet engine, shared between requests and unloaded when idle.
struct ParakeetSlot {
    engine: Option<parakeet::Parakeet>,
    last_used: Instant,
}

pub struct Asr {
    cfg: Config,
    parakeet: Arc<Mutex<ParakeetSlot>>,
    http: reqwest::Client,
}

impl Asr {
    pub fn new(cfg: &Config, http: reqwest::Client) -> Asr {
        let asr = Asr {
            cfg: cfg.clone(),
            parakeet: Arc::new(Mutex::new(ParakeetSlot { engine: None, last_used: Instant::now() })),
            http,
        };
        asr.spawn_unloader();
        asr
    }

    fn spawn_unloader(&self) {
        let mins = self.cfg.asr.parakeet.unload_after_minutes;
        if mins == 0 {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
        let slot = Arc::downgrade(&self.parakeet);
        handle.spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(60)).await;
                let Some(slot) = slot.upgrade() else { break };
                let mut g = slot.lock().await;
                if g.engine.is_some() && g.last_used.elapsed() > Duration::from_secs(mins * 60) {
                    tracing::info!("unloading idle parakeet model");
                    g.engine = None;
                }
            }
        });
    }

    /// Load the local model now (daemon startup) so the first dictation is fast.
    pub async fn preload(&self) -> Result<()> {
        if self.backends().first().map(String::as_str) != Some("parakeet") {
            return Ok(());
        }
        let slot = self.parakeet.clone();
        let cfg = self.cfg.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            let mut g = slot.blocking_lock();
            if g.engine.is_none() {
                g.engine = Some(load_parakeet(&cfg)?);
            }
            g.last_used = Instant::now();
            Ok(())
        })
        .await?
    }

    fn backends(&self) -> Vec<String> {
        let mut v = vec![self.cfg.asr.backend.clone()];
        for f in &self.cfg.asr.fallback {
            if !v.contains(f) {
                v.push(f.clone());
            }
        }
        v
    }

    /// Transcribe with the primary backend, falling back in order. `prompt_terms` are
    /// dictionary terms that remote Whisper-style backends can use as a spelling prompt.
    pub async fn transcribe(&self, audio: &Audio, prompt_terms: &[String]) -> Result<AsrOutput> {
        if audio.samples.is_empty() {
            return Ok(AsrOutput { text: String::new(), backend: "none".into(), elapsed_ms: 0 });
        }
        let mut errors = Vec::new();
        for b in self.backends() {
            let start = Instant::now();
            let r = match b.as_str() {
                "parakeet" => self.run_parakeet(audio).await,
                "openai" => openai::transcribe(&self.http, &self.cfg, audio, prompt_terms).await,
                other => Err(anyhow!("unknown ASR backend {other:?}")),
            };
            match r {
                Ok(text) => {
                    return Ok(AsrOutput { text, backend: b, elapsed_ms: start.elapsed().as_millis() as u64 });
                }
                Err(e) => {
                    tracing::warn!(backend = %b, error = %e, "ASR backend failed");
                    errors.push(format!("{b}: {e:#}"));
                }
            }
        }
        bail!("all ASR backends failed: {}", errors.join("; "))
    }

    async fn run_parakeet(&self, audio: &Audio) -> Result<String> {
        let slot = self.parakeet.clone();
        let cfg = self.cfg.clone();
        let audio = audio.clone();
        tokio::task::spawn_blocking(move || -> Result<String> {
            let mut g = slot.blocking_lock();
            if g.engine.is_none() {
                g.engine = Some(load_parakeet(&cfg)?);
            }
            g.last_used = Instant::now();
            let r = g.engine.as_mut().expect("loaded").transcribe(&audio);
            g.last_used = Instant::now();
            r
        })
        .await?
    }
}

fn load_parakeet(cfg: &Config) -> Result<parakeet::Parakeet> {
    let dir = cfg.parakeet_model_dir();
    let dylib = cfg.onnxruntime_path();
    parakeet::Parakeet::load(&dir, dylib.as_deref(), cfg.asr.parakeet.threads, &cfg.asr.parakeet.memory)
}
