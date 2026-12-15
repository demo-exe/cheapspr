//! Short audio cues when recording starts, stops or is cancelled.
//!
//! Built-in cues are synthesized and written to `$XDG_RUNTIME_DIR` on first use, then played
//! with pw-play / paplay / aplay. Custom WAV files can be set in `[sounds]`.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::OnceLock;

use crate::audio::{encode_wav, Audio, SAMPLE_RATE};
use crate::config::{expand_tilde, Config};
use crate::desktop::which;

#[derive(Debug, Clone, Copy)]
pub enum Cue {
    Start,
    Stop,
    Cancel,
}

impl Cue {
    fn name(self) -> &'static str {
        match self {
            Cue::Start => "start",
            Cue::Stop => "stop",
            Cue::Cancel => "cancel",
        }
    }

    /// (frequency Hz, duration ms) per note.
    fn notes(self) -> &'static [(f32, f32)] {
        match self {
            Cue::Start => &[(660.0, 70.0), (990.0, 90.0)],
            Cue::Stop => &[(990.0, 70.0), (660.0, 90.0)],
            Cue::Cancel => &[(440.0, 80.0), (440.0, 80.0)],
        }
    }
}

/// Play the cue without waiting for it. Failures are only logged.
pub fn play(cfg: &Config, cue: Cue) {
    let s = &cfg.sounds;
    if !s.enabled {
        return;
    }
    let custom = match cue {
        Cue::Start => &s.start,
        Cue::Stop => &s.stop,
        Cue::Cancel => &s.cancel,
    };
    let path = if custom.is_empty() { builtin(cue, s.volume) } else { Some(expand_tilde(custom)) };
    let (Some(path), Some(player)) = (path, player()) else { return };
    let mut cmd = tokio::process::Command::new(player[0]);
    cmd.args(&player[1..]).arg(&path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    tokio::spawn(async move {
        if let Err(e) = cmd.status().await {
            tracing::debug!("playing {}: {e}", path.display());
        }
    });
}

fn player() -> Option<&'static [&'static str]> {
    static P: OnceLock<Option<&'static [&'static str]>> = OnceLock::new();
    *P.get_or_init(|| {
        const CANDIDATES: &[&[&str]] = &[&["pw-play"], &["paplay"], &["aplay", "-q"]];
        let p = CANDIDATES.iter().copied().find(|c| which(c[0]));
        if p.is_none() {
            tracing::warn!("no audio player (pw-play, paplay, aplay): sound cues disabled");
        }
        p
    })
}

fn builtin(cue: Cue, volume: f32) -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    // Volume in the name, so a config change produces a fresh file.
    let path = dir.join(format!("cheapspr-{}-{}.wav", cue.name(), (volume * 100.0).round() as u32));
    if !path.exists() {
        if let Err(e) = std::fs::write(&path, encode_wav(&synth(cue, volume))) {
            tracing::warn!("writing {}: {e}", path.display());
            return None;
        }
    }
    Some(path)
}

/// Sine notes with a 5 ms attack and exponential decay, so they sound like soft "pik"s.
fn synth(cue: Cue, volume: f32) -> Audio {
    let sr = SAMPLE_RATE as f32;
    let mut samples = Vec::new();
    for &(freq, ms) in cue.notes() {
        let n = (sr * ms / 1000.0) as usize;
        let attack = (sr * 0.005) as usize;
        for i in 0..n {
            let t = i as f32 / sr;
            let env = if i < attack { i as f32 / attack as f32 } else { (-6.0 * (i - attack) as f32 / n as f32).exp() };
            samples.push(volume.clamp(0.0, 1.0) * env * (std::f32::consts::TAU * freq * t).sin());
        }
        samples.extend(std::iter::repeat_n(0.0, (sr * 0.015) as usize));
    }
    Audio { samples }
}
