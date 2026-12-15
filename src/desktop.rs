//! Desktop integration behind small traits: focused-window info, clipboard, key injection,
//! notifications. Wayland/niri implementations shell out to standard tools
//! (`niri msg`, `wl-copy`/`wl-paste`, `wtype`/`ydotool`, `notify-send`), so there are no
//! build-time dependencies on desktop libraries and other backends are easy to add.

use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::config::{Config, OutputConfig};
use crate::engine::WindowCtx;

pub fn which(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
        .unwrap_or(false)
}

async fn run(cmd: &str, args: &[&str]) -> Result<String> {
    let out = tokio::time::timeout(Duration::from_secs(5), Command::new(cmd).args(args).stdin(Stdio::null()).output())
        .await
        .map_err(|_| anyhow!("{cmd} timed out"))?
        .with_context(|| format!("running {cmd}"))?;
    if !out.status.success() {
        bail!("{cmd} {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ------------------------------------------------------------- window info

pub async fn focused_window(cfg: &Config) -> WindowCtx {
    match cfg.daemon.window_provider.as_str() {
        "niri" => niri_focused_window().await.unwrap_or_else(|e| {
            tracing::debug!("niri focused-window: {e:#}");
            WindowCtx::default()
        }),
        _ => WindowCtx::default(),
    }
}

async fn niri_focused_window() -> Result<WindowCtx> {
    let out = run("niri", &["msg", "--json", "focused-window"]).await?;
    let v: serde_json::Value = serde_json::from_str(out.trim())?;
    if v.is_null() {
        return Ok(WindowCtx::default());
    }
    Ok(WindowCtx {
        window_id: v["id"].as_i64(),
        app_id: v["app_id"].as_str().unwrap_or_default().to_string(),
        title: v["title"].as_str().unwrap_or_default().to_string(),
        bucket_override: None,
    })
}

// ---------------------------------------------------------------- clipboard

/// Current clipboard text, or None if empty / not text.
pub async fn clipboard_get() -> Option<String> {
    let types = run("wl-paste", &["--list-types"]).await.ok()?;
    if !types.lines().any(|t| t.starts_with("text/plain") || t == "UTF8_STRING" || t == "TEXT" || t == "STRING") {
        return None;
    }
    run("wl-paste", &["--no-newline", "--type", "text/plain;charset=utf-8"])
        .await
        .or(Err(()))
        .ok()
}

pub async fn clipboard_set(text: &str) -> Result<()> {
    let mut child = Command::new("wl-copy")
        .args(["--type", "text/plain;charset=utf-8"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("running wl-copy (install wl-clipboard)")?;
    let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("wl-copy stdin"))?;
    stdin.write_all(text.as_bytes()).await?;
    drop(stdin);
    // wl-copy forks to serve the selection; the parent exits quickly.
    let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
    Ok(())
}

// ------------------------------------------------------------ key injection

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Injector {
    Wtype,
    Ydotool,
}

fn pick_injector(out: &OutputConfig) -> Result<Injector> {
    match out.injector.as_str() {
        "wtype" => Ok(Injector::Wtype),
        "ydotool" => Ok(Injector::Ydotool),
        _ => {
            if which("wtype") {
                Ok(Injector::Wtype)
            } else if which("ydotool") {
                Ok(Injector::Ydotool)
            } else {
                bail!("no key injector found: install wtype (or ydotool)")
            }
        }
    }
}

/// Parse "ctrl+shift+v" into (modifiers, key).
fn parse_chord(chord: &str) -> (Vec<String>, String) {
    let parts: Vec<String> = chord.split('+').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect();
    let (key, mods) = parts.split_last().map(|(k, m)| (k.clone(), m.to_vec())).unwrap_or_else(|| ("v".into(), vec![]));
    (mods, key)
}

fn evdev_code(name: &str) -> Option<u32> {
    Some(match name {
        "ctrl" | "control" => 29,
        "shift" => 42,
        "alt" => 56,
        "super" | "logo" | "meta" => 125,
        "enter" => 28,
        "left" => 105,
        "right" => 106,
        "insert" => 110,
        "backspace" => 14,
        "v" => 47,
        "c" => 46,
        "x" => 45,
        "z" => 44,
        "a" => 30,
        _ => return None,
    })
}

fn wtype_mod(m: &str) -> &str {
    match m {
        "control" => "ctrl",
        "super" | "meta" => "logo",
        other => other,
    }
}

fn wtype_key(k: &str) -> String {
    match k {
        "enter" => "Return".into(),
        "left" => "Left".into(),
        "right" => "Right".into(),
        "insert" => "Insert".into(),
        "backspace" => "BackSpace".into(),
        other => other.into(),
    }
}

async fn press_chord(inj: Injector, chord: &str, repeat: usize) -> Result<()> {
    if repeat == 0 {
        return Ok(());
    }
    let (mods, key) = parse_chord(chord);
    match inj {
        Injector::Wtype => {
            // Batch repeats to keep the argument list reasonable.
            let mut left = repeat;
            while left > 0 {
                let n = left.min(200);
                left -= n;
                let mut args: Vec<String> = Vec::new();
                for m in &mods {
                    args.push("-M".into());
                    args.push(wtype_mod(m).into());
                }
                for _ in 0..n {
                    args.push("-k".into());
                    args.push(wtype_key(&key));
                }
                for m in mods.iter().rev() {
                    args.push("-m".into());
                    args.push(wtype_mod(m).into());
                }
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                run("wtype", &refs).await?;
            }
        }
        Injector::Ydotool => {
            let mut seq: Vec<String> = Vec::new();
            let code = |n: &str| evdev_code(n).ok_or_else(|| anyhow!("ydotool: unsupported key {n:?}"));
            for m in &mods {
                seq.push(format!("{}:1", code(m)?));
            }
            let k = code(&key)?;
            for _ in 0..repeat {
                seq.push(format!("{k}:1"));
                seq.push(format!("{k}:0"));
            }
            for m in mods.iter().rev() {
                seq.push(format!("{}:0", code(m)?));
            }
            for chunk in seq.chunks(400) {
                let mut args = vec!["key"];
                args.extend(chunk.iter().map(String::as_str));
                run("ydotool", &args).await?;
            }
        }
    }
    Ok(())
}

async fn type_text(inj: Injector, text: &str) -> Result<()> {
    match inj {
        Injector::Wtype => run("wtype", &["--", text]).await.map(|_| ()),
        Injector::Ydotool => run("ydotool", &["type", "--", text]).await.map(|_| ()),
    }
}

fn paste_chord<'a>(out: &'a OutputConfig, app_id: &str) -> &'a str {
    let app = app_id.to_ascii_lowercase();
    if !app.is_empty() && out.terminal_app_ids.iter().any(|t| t.to_ascii_lowercase() == app) {
        &out.terminal_paste_keys
    } else {
        &out.paste_keys
    }
}

/// How text ended up in the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    Inserted,
    ClipboardOnly,
}

/// Insert `text` into the focused application according to `output.method`.
/// `select_back` first selects that many characters to the left (fixup replacement).
/// `hotkey` is when the user last pressed a hotkey, whose modifiers must be up before keys are injected.
pub async fn deliver(cfg: &Config, ctx: &WindowCtx, text: &str, select_back: usize, hotkey: Instant) -> Result<Delivery> {
    let out = &cfg.output;
    if out.method == "clipboard" {
        clipboard_set(text).await?;
        return Ok(Delivery::ClipboardOnly);
    }
    let inj = pick_injector(out)?;
    tokio::time::sleep_until((hotkey + Duration::from_millis(out.pre_inject_delay_ms)).into()).await;
    if select_back > 0 {
        press_chord(inj, "shift+left", select_back).await?;
    }
    if out.method == "type" {
        if text.is_empty() && select_back > 0 {
            press_chord(inj, "backspace", 1).await?;
        } else {
            type_text(inj, text).await?;
        }
        return Ok(Delivery::Inserted);
    }
    // paste
    let saved = if out.restore_clipboard { clipboard_get().await } else { None };
    clipboard_set(text).await?;
    tokio::time::sleep(Duration::from_millis(40)).await;
    press_chord(inj, paste_chord(out, &ctx.app_id), 1).await?;
    if let Some(prev) = saved {
        let delay = out.restore_delay_ms;
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(delay)).await;
            if let Err(e) = clipboard_set(&prev).await {
                tracing::debug!("clipboard restore failed: {e:#}");
            }
        });
    }
    Ok(Delivery::Inserted)
}

/// Press Enter in the focused window. `hotkey` as in `deliver`.
pub async fn press_enter(cfg: &Config, hotkey: Instant) -> Result<()> {
    let inj = pick_injector(&cfg.output)?;
    tokio::time::sleep_until((hotkey + Duration::from_millis(cfg.output.pre_inject_delay_ms)).into()).await;
    press_chord(inj, "enter", 1).await
}

// ------------------------------------------------------------ notifications

pub fn notify(title: &str, body: &str) {
    if !which("notify-send") {
        tracing::info!("notification: {title}: {body}");
        return;
    }
    let _ = std::process::Command::new("notify-send")
        .args(["--app-name=cheapspr", "--icon=audio-input-microphone", "--expire-time=5000", title, body])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords() {
        assert_eq!(parse_chord("ctrl+shift+v"), (vec!["ctrl".into(), "shift".into()], "v".into()));
        assert_eq!(parse_chord("v"), (vec![], "v".into()));
        let out = OutputConfig::default();
        assert_eq!(paste_chord(&out, "kitty"), "ctrl+shift+v");
        assert_eq!(paste_chord(&out, "firefox"), "ctrl+v");
    }
}
