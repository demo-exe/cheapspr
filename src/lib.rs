//! cheapspr: context-aware dictation for Linux.
//!
//! Pipeline: microphone/file → ASR (local Parakeet or remote Whisper) → phonetic dictionary pass
//! (cross-language sounds-like matching) → Claude Haiku judgement → text output.
//! A second "fixup" pipeline lets a spoken comment correct the last dictation with Claude Opus.

pub mod asr;
pub mod audio;
pub mod commands;
pub mod config;
pub mod daemon;
pub mod db;
pub mod desktop;
pub mod dict;
pub mod engine;
pub mod llm;
pub mod models;
pub mod pairs;
pub mod recorder;
pub mod server;
pub mod sound;
pub mod trace;
#[cfg(feature = "tray")]
pub mod tray;
