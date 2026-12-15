//! Microphone capture by spawning a recorder process that writes raw s16le 16 kHz mono to stdout
//! (pw-record, parecord or arecord). No ALSA/PipeWire headers are needed at build time.

use std::process::Stdio;

use anyhow::{anyhow, bail, Context, Result};
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

use crate::audio::{Audio, SAMPLE_RATE};
use crate::config::RecorderConfig;
use crate::desktop::which;

fn command_line(cfg: &RecorderConfig) -> Result<Vec<String>> {
    if !(cfg.command.is_empty() || cfg.command == ["auto"]) {
        return Ok(cfg.command.clone());
    }
    let rate = SAMPLE_RATE.to_string();
    let candidates: Vec<Vec<String>> = vec![
        // --raw: without it pw-record writes a big-endian Sun AU stream to stdout.
        vec!["pw-record".into(), "--raw".into(), "--rate".into(), rate.clone(), "--channels".into(), "1".into(), "--format".into(), "s16".into(), "-".into()],
        vec!["parecord".into(), "--raw".into(), format!("--rate={rate}"), "--channels=1".into(), "--format=s16le".into()],
        vec!["arecord".into(), "-q".into(), "-t".into(), "raw".into(), "-f".into(), "S16_LE".into(), "-r".into(), rate, "-c".into(), "1".into()],
    ];
    for c in candidates {
        if which(&c[0]) {
            return Ok(c);
        }
    }
    bail!("no recorder found: install pipewire (pw-record), pulseaudio-utils (parecord) or alsa-utils (arecord)")
}

pub struct Recording {
    child: Child,
    reader: JoinHandle<Vec<u8>>,
}

impl Recording {
    pub async fn start(cfg: &RecorderConfig) -> Result<Recording> {
        let cmd = command_line(cfg)?;
        let mut child = Command::new(&cmd[0])
            .args(&cmd[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting {}", cmd[0]))?;
        let mut stdout = child.stdout.take().ok_or_else(|| anyhow!("recorder has no stdout"))?;
        let max_bytes = (cfg.max_seconds.max(1) as usize) * SAMPLE_RATE as usize * 2;
        let reader = tokio::spawn(async move {
            let mut data = Vec::with_capacity(SAMPLE_RATE as usize * 2 * 30);
            let mut chunk = vec![0u8; 8192];
            loop {
                match stdout.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if data.len() < max_bytes {
                            data.extend_from_slice(&chunk[..n]);
                        }
                    }
                }
            }
            data
        });
        tracing::info!(cmd = %cmd.join(" "), "recording started");
        Ok(Recording { child, reader })
    }

    /// Stop the recorder and return the captured audio.
    pub async fn stop(mut self) -> Result<Audio> {
        // SIGINT lets pw-record/parecord flush; fall back to kill.
        if let Some(pid) = self.child.id() {
            unsafe {
                libc_kill(pid as i32, 2);
            }
        }
        let waited = tokio::time::timeout(std::time::Duration::from_millis(800), self.child.wait()).await;
        if waited.is_err() {
            let _ = self.child.kill().await;
        }
        let data = tokio::time::timeout(std::time::Duration::from_secs(2), self.reader)
            .await
            .map_err(|_| anyhow!("recorder output did not finish"))??;
        let mut a = Audio::from_s16le(&data);
        // Drop the first 30 ms (device start-up click).
        let skip = (SAMPLE_RATE as usize * 3 / 100).min(a.samples.len());
        a.samples.drain(..skip);
        tracing::info!(secs = a.duration_secs(), rms = a.rms(), "recording stopped");
        Ok(a)
    }

    pub async fn cancel(mut self) {
        let _ = self.child.kill().await;
        self.reader.abort();
    }
}

extern "C" {
    #[link_name = "kill"]
    fn libc_kill(pid: i32, sig: i32) -> i32;
}
