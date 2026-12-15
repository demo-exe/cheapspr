//! Debug capture: one folder per dictation/fixup with the input audio, every LLM request and
//! response, and the final result. Plus a debug-level log file (see `main::init_logging`).
//!
//! The current folder travels in a tokio task-local, so the LLM client can record exchanges
//! without the folder being passed through every call. `tokio::spawn` does not inherit it.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use serde::Serialize;

use crate::audio::{encode_wav, Audio};
use crate::config::Config;

tokio::task_local! {
    static CURRENT: Arc<Trace>;
}

pub struct Trace {
    pub dir: PathBuf,
    seq: AtomicUsize,
}

impl Trace {
    /// Create `<debug dir>/<timestamp>-<kind>/`, or None when capture is off or the folder fails.
    pub fn start(cfg: &Config, kind: &str) -> Option<Arc<Trace>> {
        if !cfg.debug.enabled {
            return None;
        }
        let ts = chrono::Local::now().format("%Y%m%d-%H%M%S%.3f");
        let dir = cfg.debug_dir().join(format!("{ts}-{kind}"));
        match std::fs::create_dir_all(&dir) {
            Ok(()) => Some(Arc::new(Trace { dir, seq: AtomicUsize::new(0) })),
            Err(e) => {
                tracing::warn!("debug capture: creating {}: {e}", dir.display());
                None
            }
        }
    }

    /// The trace of the enclosing scope, else a new one.
    pub fn current_or_start(cfg: &Config, kind: &str) -> Option<Arc<Trace>> {
        Self::current().or_else(|| Self::start(cfg, kind))
    }

    pub fn current() -> Option<Arc<Trace>> {
        CURRENT.try_with(Arc::clone).ok()
    }

    pub async fn scope<F: Future>(trace: Option<Arc<Trace>>, f: F) -> F::Output {
        match trace {
            Some(t) => CURRENT.scope(t, f).await,
            None => f.await,
        }
    }

    pub fn write(&self, name: &str, bytes: &[u8]) {
        let p = self.dir.join(name);
        if let Err(e) = std::fs::write(&p, bytes) {
            tracing::warn!("debug capture: writing {}: {e}", p.display());
        }
    }

    pub fn json(&self, name: &str, v: &impl Serialize) {
        match serde_json::to_vec_pretty(v) {
            Ok(b) => self.write(name, &b),
            Err(e) => tracing::warn!("debug capture: serializing {name}: {e}"),
        }
    }

    pub fn audio(&self, name: &str, a: &Audio) {
        self.write(name, &encode_wav(a));
    }

    /// Write `NN-<label>.json`, numbered in call order.
    pub fn numbered(&self, label: &str, v: &impl Serialize) {
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.json(&format!("{n:02}-{label}.json"), v);
    }
}

/// Write a JSON file into a trace folder known only by path (e.g. after the scope ended).
pub fn write_json_at(dir: Option<&Path>, name: &str, v: &impl Serialize) {
    if let Some(d) = dir {
        if let Ok(b) = serde_json::to_vec_pretty(v) {
            let _ = std::fs::write(d.join(name), b);
        }
    }
}

/// Delete trace folders older than `debug.keep_days` (0 keeps everything).
pub fn prune(cfg: &Config) {
    if !cfg.debug.enabled || cfg.debug.keep_days == 0 {
        return;
    }
    let cutoff = SystemTime::now() - Duration::from_secs(cfg.debug.keep_days * 86_400);
    let Ok(entries) = std::fs::read_dir(cfg.debug_dir()) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let old = e.metadata().and_then(|m| m.modified()).map(|t| t < cutoff).unwrap_or(false);
        if old && p.is_dir() && is_trace_dir(&p) {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
}

fn is_trace_dir(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).map(|n| n.len() > 15 && n.as_bytes()[8] == b'-').unwrap_or(false)
}
