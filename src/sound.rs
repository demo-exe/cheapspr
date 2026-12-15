//! Short audio cues for recording (start, stop, cancel) and for confirming with Enter.
//!
//! Built-in cues are synthesized and written to `$XDG_RUNTIME_DIR` on first use, then played
//! with pw-play / paplay / aplay. Custom WAV files can be set in `[sounds]`.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;

use tokio::process::Command;
use tokio::sync::oneshot;

use crate::audio::{encode_wav, Audio, SAMPLE_RATE};
use crate::config::{expand_tilde, Config};
use crate::desktop::which;

#[derive(Debug, Clone, Copy)]
pub enum Cue {
    Start,
    Stop,
    Cancel,
    Enter,
    /// The time to confirm with Enter is over.
    Expire,
}

impl Cue {
    fn name(self) -> &'static str {
        match self {
            Cue::Start => "start",
            Cue::Stop => "stop",
            Cue::Cancel => "cancel",
            Cue::Enter => "enter",
            Cue::Expire => "expire",
        }
    }

    /// (frequency Hz, duration ms) per note.
    fn notes(self) -> &'static [(f32, f32)] {
        match self {
            Cue::Start => &[(660.0, 70.0), (990.0, 90.0)],
            Cue::Stop => &[(990.0, 70.0), (660.0, 90.0)],
            Cue::Cancel => &[(440.0, 80.0), (440.0, 80.0)],
            Cue::Enter => &[(1320.0, 90.0)],
            Cue::Expire => &[(520.0, 70.0)],
        }
    }
}

/// Cues of one recording, or of the time to confirm with Enter. An idle sink is suspended after a few seconds, and the device
/// (Bluetooth headsets above all) swallows the first few hundred ms after waking up, which is
/// longer than a cue. A silent stream keeps it awake from the start of the session to its closing cue.
pub struct Session {
    end: oneshot::Sender<PathBuf>,
}

impl Session {
    /// Wake the output and play the start cue, in the background. Failures are only logged.
    /// Dropping the session without `finish` releases the output silently.
    pub fn start(cfg: &Config) -> Option<Session> {
        Self::open(cfg, Some(Cue::Start))
    }

    /// Wake the output without a start cue, so that a closing cue after `wake_ms` plays without delay.
    pub fn start_silent(cfg: &Config) -> Option<Session> {
        Self::open(cfg, None)
    }

    fn open(cfg: &Config, first: Option<Cue>) -> Option<Session> {
        if !cfg.sounds.enabled {
            return None;
        }
        let player = player()?;
        let start = first.and_then(|c| cue_path(cfg, c));
        let wake = Duration::from_millis(cfg.sounds.wake_ms);
        let (end, end_rx) = oneshot::channel::<PathBuf>();
        tokio::spawn(async move {
            // Held until the end cue has been played (kill_on_drop).
            let _keep_awake = match player.silence.map(|args| command(player.cmd, args).spawn()) {
                Some(Ok(child)) => {
                    tokio::time::sleep(wake).await;
                    Some(child)
                }
                Some(Err(e)) => {
                    tracing::debug!("keeping the audio output awake: {e}");
                    None
                }
                None => None,
            };
            if let Some(path) = start {
                play(player, &path).await;
            }
            if let Ok(path) = end_rx.await {
                play(player, &path).await;
            }
        });
        Some(Session { end })
    }

    /// Play the closing cue (after the start cue, if that is still pending) and release the output.
    pub fn finish(self, cfg: &Config, cue: Cue) {
        if let Some(path) = cue_path(cfg, cue) {
            let _ = self.end.send(path);
        }
    }
}

fn cue_path(cfg: &Config, cue: Cue) -> Option<PathBuf> {
    let s = &cfg.sounds;
    let custom = match cue {
        Cue::Start => &s.start,
        Cue::Stop => &s.stop,
        Cue::Cancel => &s.cancel,
        Cue::Enter => &s.enter,
        Cue::Expire => &s.expire,
    };
    if custom.is_empty() { builtin(cue, s.volume) } else { Some(expand_tilde(custom)) }
}

fn command(cmd: &str, args: &[&str]) -> Command {
    let mut c = Command::new(cmd);
    c.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
    c
}

async fn play(player: &Player, path: &Path) {
    match command(player.cmd, player.args).arg(path).status().await {
        Ok(s) if s.success() => {}
        Ok(s) => tracing::debug!("playing {}: {} {s}", path.display(), player.cmd),
        Err(e) => tracing::debug!("playing {}: {e}", path.display()),
    }
}

struct Player {
    cmd: &'static str,
    args: &'static [&'static str],
    /// Arguments that play endless silence.
    silence: Option<&'static [&'static str]>,
}

const PLAYERS: &[Player] = &[
    Player {
        cmd: "pw-play",
        args: &[],
        silence: Some(&["--raw", "--rate", "48000", "--channels", "2", "--format", "s16", "/dev/zero"]),
    },
    Player {
        cmd: "paplay",
        args: &[],
        silence: Some(&["--raw", "--rate=48000", "--channels=2", "--format=s16le", "/dev/zero"]),
    },
    // No silent stream: without a mixer it would hold the device and block the cues.
    Player { cmd: "aplay", args: &["-q"], silence: None },
];

fn player() -> Option<&'static Player> {
    static P: OnceLock<Option<&'static Player>> = OnceLock::new();
    *P.get_or_init(|| {
        let p = PLAYERS.iter().find(|p| which(p.cmd));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Plays to the default output: `cargo test --lib sound -- --ignored`.
    #[tokio::test]
    #[ignore]
    async fn session_plays_both_cues() {
        let cfg = Config::default();
        let s = Session::start(&cfg).expect("sounds enabled and a player installed");
        tokio::time::sleep(Duration::from_secs(8)).await;
        s.finish(&cfg, Cue::Stop);
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}
