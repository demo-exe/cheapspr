//! Configuration (`~/.config/cheapspr/config.toml`) and well-known paths.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const APP: &str = "cheapspr";

/// Default config written by `cheapspr config init`. Every key is optional;
/// missing keys fall back to the defaults in the `Default` impls below.
pub const DEFAULT_CONFIG_TOML: &str = include_str!("../config.example.toml");

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub asr: AsrConfig,
    pub dictionary: DictionaryConfig,
    pub llm: LlmConfig,
    pub output: OutputConfig,
    pub recorder: RecorderConfig,
    pub server: ServerConfig,
    pub daemon: DaemonConfig,
    pub debug: DebugConfig,
    pub sounds: SoundsConfig,
    pub confirm: ConfirmConfig,
}

/// Right after text was inserted, the dictate hotkey presses Enter instead of starting a recording.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfirmConfig {
    pub enabled: bool,
    /// How long that lasts: `base_ms` plus `per_word_ms` for every inserted word, at most `max_ms`.
    pub base_ms: u64,
    pub per_word_ms: u64,
    pub max_ms: u64,
}

impl Default for ConfirmConfig {
    fn default() -> Self {
        Self { enabled: false, base_ms: 2000, per_word_ms: 150, max_ms: 8000 }
    }
}

impl ConfirmConfig {
    pub fn window(&self, text: &str) -> std::time::Duration {
        let words = text.split_whitespace().count() as u64;
        std::time::Duration::from_millis((self.base_ms + self.per_word_ms * words).min(self.max_ms))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SoundsConfig {
    /// Beep when recording starts, stops or is cancelled, and for `[confirm]`.
    pub enabled: bool,
    /// Volume of the built-in cues (0-1).
    pub volume: f32,
    /// Time the audio output gets to wake up before the first cue. Recording is already running.
    pub wake_ms: u64,
    /// Custom WAV files instead of the built-in cues (empty = built-in).
    pub start: String,
    pub stop: String,
    pub cancel: String,
    pub enter: String,
    pub expire: String,
}

impl Default for SoundsConfig {
    fn default() -> Self {
        Self { enabled: true, volume: 0.25, wake_ms: 400, start: String::new(), stop: String::new(), cancel: String::new(), enter: String::new(), expire: String::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DebugConfig {
    /// Save audio, LLM requests/responses and results per dictation, plus a debug log.
    pub enabled: bool,
    /// Empty = `<data_dir>/debug`.
    pub dir: String,
    /// Trace folders older than this are deleted at startup (0 = keep forever).
    pub keep_days: u64,
    /// Filter for `<dir>/cheapspr.log` (tracing EnvFilter syntax).
    pub log_filter: String,
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            dir: String::new(),
            keep_days: 14,
            log_filter: "info,cheapspr=debug".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    /// Primary backend: "parakeet" (local) or "openai" (remote OpenAI-compatible endpoint).
    pub backend: String,
    /// Backends tried in order if the primary fails.
    pub fallback: Vec<String>,
    /// Language hint: "auto", "pl", "en".
    pub language: String,
    pub parakeet: ParakeetConfig,
    pub openai: OpenAiAsrConfig,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            backend: "parakeet".into(),
            fallback: vec![],
            language: "auto".into(),
            parakeet: ParakeetConfig::default(),
            openai: OpenAiAsrConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParakeetConfig {
    /// Directory with nemo128.onnx, encoder-model(.int8).onnx, decoder_joint-model(.int8).onnx, vocab.txt.
    /// Empty = `<data_dir>/models/parakeet-tdt-0.6b-v3-int8`.
    pub model_dir: String,
    /// Path to libonnxruntime.so. Empty = env ORT_DYLIB_PATH, then `<data_dir>/lib/onnxruntime-*/lib/libonnxruntime.so`,
    /// then the system library search path.
    pub onnxruntime: String,
    /// Intra-op threads (0 = available CPUs, capped at 8).
    pub threads: usize,
    /// Unload the model after this many idle minutes (0 = keep loaded).
    pub unload_after_minutes: u64,
    /// "auto" (low when < 3 GB RAM is available), "normal", "low" (no arena / prepacking: less RAM, a bit slower).
    pub memory: String,
}

impl Default for ParakeetConfig {
    fn default() -> Self {
        Self { model_dir: String::new(), onnxruntime: String::new(), threads: 0, unload_after_minutes: 30, memory: "auto".into() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenAiAsrConfig {
    /// Base URL; `/audio/transcriptions` is appended.
    pub base_url: String,
    pub api_key: String,
    pub api_key_env: String,
    pub model: String,
    /// Optional `prompt` sent with the request; `{terms}` is replaced with dictionary terms (helps Whisper).
    pub prompt: String,
    pub timeout_secs: u64,
}

impl Default for OpenAiAsrConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            api_key: String::new(),
            api_key_env: "OPENAI_API_KEY".into(),
            model: "whisper-1".into(),
            prompt: "{terms}".into(),
            timeout_secs: 60,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DictionaryConfig {
    /// Minimum phonetic similarity (0..1) for a span to be reported as a candidate.
    pub threshold: f32,
    /// Longest ASR word window compared against a term.
    pub max_window: usize,
    pub max_candidates_per_span: usize,
    pub max_spans: usize,
    /// Grapheme-to-phoneme backend: "auto" (espeak-ng if installed, else rules), "rules", "espeak".
    pub g2p: String,
    /// Path of the editable TOML view of the dictionary (empty = `<data_dir>/dictionary.toml`).
    pub toml_path: String,
}

impl Default for DictionaryConfig {
    fn default() -> Self {
        Self {
            threshold: 0.72,
            max_window: 4,
            max_candidates_per_span: 3,
            max_spans: 20,
            g2p: "auto".into(),
            toml_path: String::new(),
        }
    }
}

/// Where an LLM stage runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// The local `claude` CLI, billed to the user's Claude subscription.
    Subscription,
    /// The OpenRouter API, billed per token.
    Api,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ClaudeCodeConfig {
    /// Claude Code executable (name on PATH or a path).
    pub command: String,
    /// File with a token from `claude setup-token`. Empty = the CLI's own login.
    pub oauth_token_file: String,
}

impl Default for ClaudeCodeConfig {
    fn default() -> Self {
        Self { command: "claude".into(), oauth_token_file: String::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// OpenRouter API key. Prefer `api_key_env` or `api_key_file` over putting the secret here.
    pub api_key: String,
    pub api_key_env: String,
    /// File containing the key (first line). `~` is expanded.
    pub api_key_file: String,
    pub base_url: String,
    /// OpenRouter providers tried first, in order (others remain as fallback). Empty = OpenRouter's choice.
    pub providers: Vec<String>,
    pub claude_code: ClaudeCodeConfig,
    pub correct: CorrectConfig,
    pub fixup: FixupConfig,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            api_key_env: "OPENROUTER_API_KEY".into(),
            api_key_file: String::new(),
            base_url: "https://openrouter.ai/api".into(),
            providers: vec!["anthropic".into()],
            claude_code: ClaudeCodeConfig::default(),
            correct: CorrectConfig::default(),
            fixup: FixupConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CorrectConfig {
    pub enabled: bool,
    pub backend: Backend,
    pub model: String,
    pub effort: String,
    pub timeout_secs: u64,
    /// How many previous dictations from the same window are given as context.
    pub history_items: usize,
    /// Only history younger than this is used as context.
    pub history_window_minutes: i64,
    /// Skip the LLM when the matcher found no candidates and the text has fewer words than this
    /// (0 = always call the LLM).
    pub skip_if_no_candidates_and_words_below: usize,
    /// Remove filler words (yyy, eee, um, uh).
    pub remove_fillers: bool,
    /// Extra instructions appended to the system prompt.
    pub extra_instructions: String,
}

impl Default for CorrectConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            backend: Backend::Subscription,
            model: "anthropic/claude-haiku-5.5".into(),
            effort: "low".into(),
            timeout_secs: 10,
            history_items: 5,
            history_window_minutes: 30,
            skip_if_no_candidates_and_words_below: 0,
            remove_fillers: true,
            extra_instructions: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FixupConfig {
    pub backend: Backend,
    pub model: String,
    pub effort: String,
    pub max_turns: usize,
    pub web_search: bool,
    pub web_search_max_uses: u32,
    /// Models tried in order when the main one is unavailable (API: also when it refuses).
    pub fallback_models: Vec<String>,
    /// Let the fixup agent add/modify dictionary terms on its own (every change is logged and notified).
    pub auto_learn: bool,
    pub timeout_secs: u64,
    pub extra_instructions: String,
}

impl Default for FixupConfig {
    fn default() -> Self {
        Self {
            backend: Backend::Subscription,
            model: "anthropic/claude-opus-5.5".into(),
            effort: "high".into(),
            max_turns: 12,
            web_search: true,
            web_search_max_uses: 5,
            fallback_models: Vec::new(),
            auto_learn: true,
            timeout_secs: 180,
            extra_instructions: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    /// "paste" (clipboard + paste keystroke), "type" (synthesize keystrokes), "clipboard" (copy only).
    pub method: String,
    /// Key injector: "auto" (wtype, then ydotool), "wtype", "ydotool".
    pub injector: String,
    pub paste_keys: String,
    /// Paste chord for terminal emulators (matched by app_id, case-insensitive).
    pub terminal_paste_keys: String,
    pub terminal_app_ids: Vec<String>,
    pub restore_clipboard: bool,
    pub restore_delay_ms: u64,
    /// Append a space after the inserted text so consecutive dictations don't run together.
    pub append_space: bool,
    /// Minimum time between a hotkey press and injected keys (lets its modifier keys be released).
    pub pre_inject_delay_ms: u64,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            method: "paste".into(),
            injector: "auto".into(),
            paste_keys: "ctrl+v".into(),
            terminal_paste_keys: "ctrl+shift+v".into(),
            terminal_app_ids: [
                "foot", "footclient", "alacritty", "kitty", "org.wezfurlong.wezterm", "com.mitchellh.ghostty",
                "org.gnome.ptyxis", "org.gnome.console", "org.kde.konsole", "konsole", "xterm", "st",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            restore_clipboard: true,
            restore_delay_ms: 400,
            append_space: true,
            pre_inject_delay_ms: 120,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RecorderConfig {
    /// "auto" tries pw-record, parecord, arecord. Or a custom command line that writes raw
    /// signed 16-bit little-endian mono PCM at 16 kHz to stdout.
    pub command: Vec<String>,
    pub max_seconds: u64,
    /// Trim leading/trailing silence before ASR.
    pub trim_silence: bool,
}

impl Default for RecorderConfig {
    fn default() -> Self {
        Self { command: vec!["auto".into()], max_seconds: 600, trim_silence: true }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    /// Run the OpenAI-compatible HTTP API inside the daemon.
    pub enabled: bool,
    pub listen: String,
    /// If non-empty, requests must send `Authorization: Bearer <api_key>`.
    pub api_key: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self { enabled: true, listen: "127.0.0.1:8765".into(), api_key: String::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DaemonConfig {
    pub tray: bool,
    pub notifications: bool,
    /// Also notify when recording starts/stops (the tray icon already shows it).
    pub notify_recording: bool,
    /// Socket path (empty = `$XDG_RUNTIME_DIR/cheapspr.sock`).
    pub socket: String,
    /// Window-context provider: "niri" or "none".
    pub window_provider: String,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            tray: true,
            notifications: true,
            notify_recording: false,
            socket: String::new(),
            window_provider: "niri".into(),
        }
    }
}

// ---------------------------------------------------------------------------

pub fn expand_tilde(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(p)
}

fn project_dirs() -> Option<directories::ProjectDirs> {
    directories::ProjectDirs::from("", "", APP)
}

pub fn config_dir() -> PathBuf {
    if let Ok(p) = std::env::var("CHEAPSPR_CONFIG_DIR") {
        return PathBuf::from(p);
    }
    project_dirs().map(|d| d.config_dir().to_path_buf()).unwrap_or_else(|| expand_tilde("~/.config/cheapspr"))
}

pub fn data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("CHEAPSPR_DATA_DIR") {
        return PathBuf::from(p);
    }
    project_dirs().map(|d| d.data_dir().to_path_buf()).unwrap_or_else(|| expand_tilde("~/.local/share/cheapspr"))
}

pub fn default_config_path() -> PathBuf {
    config_dir().join("config.toml")
}

impl Config {
    pub fn load(path: Option<&Path>) -> Result<Config> {
        let path = path.map(Path::to_path_buf).unwrap_or_else(default_config_path);
        if !path.exists() {
            return Ok(Config::default());
        }
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let cfg: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Ok(cfg)
    }

    pub fn debug_dir(&self) -> PathBuf {
        if self.debug.dir.is_empty() {
            data_dir().join("debug")
        } else {
            expand_tilde(&self.debug.dir)
        }
    }

    pub fn db_path(&self) -> PathBuf {
        data_dir().join("cheapspr.db")
    }

    pub fn dictionary_toml_path(&self) -> PathBuf {
        if self.dictionary.toml_path.is_empty() {
            data_dir().join("dictionary.toml")
        } else {
            expand_tilde(&self.dictionary.toml_path)
        }
    }

    pub fn socket_path(&self) -> PathBuf {
        if !self.daemon.socket.is_empty() {
            return expand_tilde(&self.daemon.socket);
        }
        let base = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        base.join("cheapspr.sock")
    }

    pub fn parakeet_model_dir(&self) -> PathBuf {
        if self.asr.parakeet.model_dir.is_empty() {
            data_dir().join("models").join("parakeet-tdt-0.6b-v3-int8")
        } else {
            expand_tilde(&self.asr.parakeet.model_dir)
        }
    }

    /// Resolve libonnxruntime.so. Returns None to let the loader search the system path.
    pub fn onnxruntime_path(&self) -> Option<PathBuf> {
        if !self.asr.parakeet.onnxruntime.is_empty() {
            return Some(expand_tilde(&self.asr.parakeet.onnxruntime));
        }
        if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
            return Some(PathBuf::from(p));
        }
        let lib = data_dir().join("lib");
        if let Ok(rd) = std::fs::read_dir(&lib) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path().join("lib").join("libonnxruntime.so"))
                .filter(|p| p.exists())
                .collect();
            found.sort();
            if let Some(p) = found.pop() {
                return Some(p);
            }
        }
        None
    }

    /// Resolve the OpenRouter key: explicit key, key file, then env var.
    pub fn llm_key(&self) -> Option<String> {
        let l = &self.llm;
        if !l.api_key.trim().is_empty() {
            return Some(l.api_key.trim().to_string());
        }
        if !l.api_key_file.is_empty() {
            if let Ok(s) = std::fs::read_to_string(expand_tilde(&l.api_key_file)) {
                if let Some(line) = s.lines().map(str::trim).find(|x| !x.is_empty()) {
                    return Some(line.to_string());
                }
            }
        }
        for var in [l.api_key_env.as_str(), "OPENROUTER_API_KEY"] {
            if var.is_empty() {
                continue;
            }
            if let Ok(v) = std::env::var(var) {
                if !v.trim().is_empty() {
                    return Some(v.trim().to_string());
                }
            }
        }
        None
    }

    pub fn openai_asr_key(&self) -> Option<String> {
        let o = &self.asr.openai;
        if !o.api_key.trim().is_empty() {
            return Some(o.api_key.trim().to_string());
        }
        if !o.api_key_env.is_empty() {
            if let Ok(v) = std::env::var(&o.api_key_env) {
                if !v.trim().is_empty() {
                    return Some(v.trim().to_string());
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_parses() {
        let cfg: Config = toml::from_str(DEFAULT_CONFIG_TOML).unwrap();
        assert_eq!(cfg.asr.backend, "parakeet");
        assert_eq!(cfg.llm.correct.model, "anthropic/claude-haiku-5.5");
    }

    #[test]
    fn empty_config_is_default() {
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.server.listen, "127.0.0.1:8765");
        assert_eq!((cfg.llm.correct.backend, cfg.llm.fixup.backend), (Backend::Subscription, Backend::Subscription));
    }

    #[test]
    fn confirm_window_grows_with_the_text() {
        let c = ConfirmConfig::default();
        assert_eq!(c.window("two words ").as_millis(), 2300);
        assert_eq!(c.window(&"word ".repeat(100)).as_millis(), 8000);
    }

    #[test]
    fn backend_is_set_per_stage() {
        let cfg: Config = toml::from_str("[llm.fixup]\nbackend = \"api\"").unwrap();
        assert_eq!((cfg.llm.correct.backend, cfg.llm.fixup.backend), (Backend::Subscription, Backend::Api));
        assert!(toml::from_str::<Config>("[llm.correct]\nbackend = \"other\"").is_err());
    }
}
