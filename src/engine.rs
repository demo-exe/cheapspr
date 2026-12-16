//! The pipeline: ASR → phonetic dictionary pass → Haiku judgement → history,
//! and the fixup pipeline. Shared by the CLI, the daemon and the HTTP API.

use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use cheapspr_phonetics::tokenize::exact_key;
use chrono::Utc;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::oneshot;

use crate::asr::Asr;
use crate::audio::{trim_silence, Audio};
use crate::config::Config;
use crate::db::{Db, Dictation, Term};
use crate::dict::{self, AnnotatedSpan, Annotation, Dictionary};
use crate::llm::Llm;
use crate::pairs::{self, Pair, Vote};
use crate::trace::Trace;
use crate::llm::correct::{self, Correction, CorrectInput};
use crate::llm::fixup::{self, FixupInput, FixupOutcome, Toolbox, UpsertInput};

/// Where a dictation goes (used for per-window history context).
#[derive(Debug, Clone, Default, Serialize)]
pub struct WindowCtx {
    pub window_id: Option<i64>,
    pub app_id: String,
    pub title: String,
    /// Overrides the computed bucket (e.g. "api").
    pub bucket_override: Option<String>,
}

impl WindowCtx {
    pub fn bucket(&self) -> String {
        if let Some(b) = &self.bucket_override {
            return b.clone();
        }
        match (self.window_id, self.app_id.is_empty()) {
            (Some(id), _) => format!("win:{id}"),
            (None, false) => format!("app:{}", self.app_id),
            _ => "none".into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Depth {
    /// ASR only.
    Raw,
    /// ASR + dictionary annotation (+ forced replacements).
    Dict,
    /// Full pipeline including the LLM.
    Full,
}

impl Depth {
    pub fn parse(s: &str) -> Depth {
        match s.to_ascii_lowercase().as_str() {
            "raw" | "asr" => Depth::Raw,
            "dict" | "dictionary" => Depth::Dict,
            _ => Depth::Full,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DictationResult {
    pub id: i64,
    pub raw: String,
    pub asr_backend: String,
    pub annotation: Annotation,
    pub correction: Option<Correction>,
    pub llm_error: Option<String>,
    pub final_text: String,
    pub timings: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub debug_dir: Option<std::path::PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FixupResult {
    pub id: i64,
    pub target_id: i64,
    pub comment_raw: String,
    pub previous_inserted: String,
    pub text: String,
    pub outcome: FixupOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub debug_dir: Option<std::path::PathBuf>,
}

pub type Notifier = Arc<dyn Fn(&str, &str) + Send + Sync>;

pub struct Engine {
    pub cfg: Config,
    db: Mutex<Db>,
    dict: RwLock<Dictionary>,
    /// Held while a change goes to the DB and then to `dict`, so that both see the same order.
    dict_writes: Mutex<()>,
    asr: Asr,
    llm: Llm,
    notifier: Notifier,
}

pub fn http_client() -> reqwest::Client {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::Client::builder()
        .user_agent(concat!("cheapspr/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("http client")
}

impl Engine {
    pub fn new(cfg: Config, notifier: Notifier) -> Result<Arc<Engine>> {
        let db = Db::open(&cfg.db_path())?;
        Self::from_db(cfg, db, notifier)
    }

    pub(crate) fn from_db(cfg: Config, db: Db, notifier: Notifier) -> Result<Arc<Engine>> {
        let dict = Dictionary::load(&db, &cfg)?;
        let http = http_client();
        let asr = Asr::new(&cfg, http.clone());
        let llm = Llm::new(&cfg, http);
        Ok(Arc::new(Engine {
            cfg,
            db: Mutex::new(db),
            dict: RwLock::new(dict),
            dict_writes: Mutex::new(()),
            asr,
            llm,
            notifier,
        }))
    }

    pub fn with_db<T>(&self, f: impl FnOnce(&Db) -> Result<T>) -> Result<T> {
        let g = self.db.lock().map_err(|_| anyhow!("db lock poisoned"))?;
        f(&g)
    }

    pub fn with_dict<T>(&self, f: impl FnOnce(&Dictionary) -> T) -> T {
        let g = self.dict.read().unwrap_or_else(|e| e.into_inner());
        f(&g)
    }

    pub fn notify(&self, title: &str, body: &str) {
        (self.notifier)(title, body)
    }

    /// Why the correction stage cannot run, or None when it can.
    pub fn correct_unavailable(&self) -> Option<&'static str> {
        self.llm.unavailable(self.cfg.llm.correct.backend)
    }

    /// Why fixups cannot run, or None when they can.
    pub fn fixup_unavailable(&self) -> Option<&'static str> {
        self.llm.unavailable(self.cfg.llm.fixup.backend)
    }

    /// Get the correction stage ready for a dictation that is about to arrive.
    pub fn prepare_correction(&self) {
        correct::prepare(&self.llm, &self.cfg.llm.correct);
    }

    /// Undo `prepare_correction` when the dictation did not need it.
    pub fn release_correction(&self) {
        self.llm.claude.release();
    }

    pub async fn preload(&self) -> Result<()> {
        self.asr.preload().await
    }

    // -------------------------------------------------------------- dictation

    pub async fn dictate_audio(&self, audio: &Audio, ctx: &WindowCtx, kind: &str, depth: Depth) -> Result<DictationResult> {
        self.dictate_audio_early(audio, ctx, kind, depth, None).await
    }

    /// Like `dictate_audio`, but sends the final text to `early` as soon as it is known, which can
    /// be before the result is complete. `early` is dropped unused if that does not happen.
    pub async fn dictate_audio_early(
        &self,
        audio: &Audio,
        ctx: &WindowCtx,
        kind: &str,
        depth: Depth,
        early: Option<oneshot::Sender<String>>,
    ) -> Result<DictationResult> {
        let trace = Trace::current_or_start(&self.cfg, kind);
        if let Some(t) = &trace {
            t.audio("audio.wav", audio);
        }
        if depth == Depth::Full {
            self.prepare_correction();
        }
        let run = async {
            let audio = if self.cfg.recorder.trim_silence { trim_silence(audio) } else { audio.clone() };
            let terms = self.with_dict(|d| d.canonical_list());
            let t0 = Instant::now();
            let asr = self.asr.transcribe(&audio, &terms).await?;
            let timings = json!({"asr_ms": t0.elapsed().as_millis() as u64});
            self.process_text_early(&asr.text, ctx, kind, depth, audio.duration_secs() as f64, &asr.backend, timings, early).await
        };
        let r = Trace::scope(trace.clone(), run).await;
        self.release_correction();
        finish_trace(trace.as_deref(), ctx, &r);
        r
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn process_text(
        &self,
        raw: &str,
        ctx: &WindowCtx,
        kind: &str,
        depth: Depth,
        audio_secs: f64,
        asr_backend: &str,
        timings: Value,
    ) -> Result<DictationResult> {
        self.process_text_early(raw, ctx, kind, depth, audio_secs, asr_backend, timings, None).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_text_early(
        &self,
        raw: &str,
        ctx: &WindowCtx,
        kind: &str,
        depth: Depth,
        audio_secs: f64,
        asr_backend: &str,
        timings: Value,
        early: Option<oneshot::Sender<String>>,
    ) -> Result<DictationResult> {
        let trace = Trace::current_or_start(&self.cfg, kind);
        let run = self.process_text_inner(raw, ctx, kind, depth, audio_secs, asr_backend, timings, early);
        let mut r = Trace::scope(trace.clone(), run).await;
        if let Ok(res) = &mut r {
            res.debug_dir = trace.as_ref().map(|t| t.dir.clone());
        }
        finish_trace(trace.as_deref(), ctx, &r);
        r
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_text_inner(
        &self,
        raw: &str,
        ctx: &WindowCtx,
        kind: &str,
        depth: Depth,
        audio_secs: f64,
        asr_backend: &str,
        mut timings: Value,
        mut early: Option<oneshot::Sender<String>>,
    ) -> Result<DictationResult> {
        let raw = raw.trim().to_string();
        let t_dict = Instant::now();
        let annotation = if depth == Depth::Raw {
            Annotation { spans: vec![], forced_text: raw.clone() }
        } else {
            self.with_dict(|d| d.annotate(&raw))
        };
        timings["dict_ms"] = json!(t_dict.elapsed().as_millis() as u64);

        let bucket = ctx.bucket();
        let mut correction = None;
        let mut llm_error = None;
        let mut final_text = annotation.forced_text.clone();

        if depth == Depth::Full && !raw.is_empty() && self.cfg.llm.correct.enabled {
            let words = raw.split_whitespace().count();
            let skip = annotation.spans.is_empty()
                && self.cfg.llm.correct.skip_if_no_candidates_and_words_below > 0
                && words < self.cfg.llm.correct.skip_if_no_candidates_and_words_below;
            if let Some(why) = self.correct_unavailable() {
                llm_error = Some(format!("LLM stage skipped: {why}"));
            } else if !skip {
                let recent = self.recent_context(&bucket, None)?;
                let t_llm = Instant::now();
                let input = CorrectInput {
                    raw: &raw,
                    annotation: &annotation,
                    app_id: &ctx.app_id,
                    window_title: &ctx.title,
                    recent: &recent,
                };
                let mut on_text = |text: &str| {
                    timings["llm_text_ms"] = json!(t_llm.elapsed().as_millis() as u64);
                    if plausible_correction(&raw, text) {
                        if let Some(tx) = early.take() {
                            let _ = tx.send(strip_json_residue(&raw, text));
                        }
                    }
                };
                match correct::correct(&self.llm, &self.cfg.llm.correct, &input, &mut on_text).await {
                    Ok(c) => {
                        if plausible_correction(&raw, &c.text) {
                            final_text = strip_json_residue(&raw, &c.text);
                        } else {
                            llm_error = Some(format!("discarded implausible LLM output: {:?}", c.text));
                        }
                        correction = Some(c);
                    }
                    Err(e) => {
                        tracing::warn!("LLM correction failed: {e:#}");
                        llm_error = Some(format!("{e:#}"));
                    }
                }
                timings["llm_ms"] = json!(t_llm.elapsed().as_millis() as u64);
            }
        }

        let d = Dictation {
            created_at: Utc::now(),
            kind: kind.into(),
            window_id: ctx.window_id,
            app_id: ctx.app_id.clone(),
            window_title: ctx.title.clone(),
            bucket,
            asr_backend: asr_backend.into(),
            raw_text: raw.clone(),
            annotations: serde_json::to_value(&annotation.spans)?,
            llm_text: correction.as_ref().map(|c| c.text.clone()),
            final_text: final_text.clone(),
            changes: serde_json::to_value(correction.as_ref().map(|c| &c.changes))?,
            audio_secs,
            timings: timings.clone(),
            ..Default::default()
        };
        let used = annotation.term_ids();
        let id = self.with_db(|db| {
            let id = db.insert_dictation(&d)?;
            // Count a term as used when it appears in the final text.
            let lower = final_text.to_lowercase();
            let used: Vec<i64> = self.with_dict(|dict| {
                used.into_iter()
                    .filter(|tid| dict.get(*tid).map(|t| lower.contains(&t.canonical.to_lowercase())).unwrap_or(false))
                    .collect()
            });
            db.bump_term_uses(&used)?;
            Ok(id)
        })?;
        if correction.is_some() && llm_error.is_none() && pairs::learns_from(kind) {
            self.learn(pairs::correction_votes(&raw, &annotation.spans, &final_text));
        }
        Ok(DictationResult {
            id,
            raw,
            asr_backend: asr_backend.into(),
            annotation,
            correction,
            llm_error,
            final_text,
            timings,
            debug_dir: None,
        })
    }

    /// Store the outcome of suggestions and use it from the next dictation on.
    fn learn(&self, votes: Vec<(Pair, Vote)>) {
        let _w = self.dict_writes.lock().unwrap_or_else(|e| e.into_inner());
        for (pair, vote) in votes {
            match self.with_db(|db| db.vote(&pair, vote)) {
                Ok(Some(b)) => self.dict.write().unwrap_or_else(|e| e.into_inner()).set_balance(pair, b),
                Ok(None) => {}
                Err(e) => tracing::warn!("scoring a suggestion: {e:#}"),
            }
        }
    }

    pub fn record_inserted(&self, id: i64, inserted: &str) {
        let _ = self.with_db(|db| db.set_inserted_text(id, inserted));
    }

    /// Final texts of recent dictations in the bucket, oldest first.
    fn recent_context(&self, bucket: &str, before_id: Option<i64>) -> Result<Vec<String>> {
        let c = &self.cfg.llm.correct;
        if c.history_items == 0 {
            return Ok(vec![]);
        }
        let since = Utc::now() - chrono::Duration::minutes(c.history_window_minutes.max(1));
        let mut rows = self.with_db(|db| db.recent_in_bucket(bucket, since, c.history_items + 1, None))?;
        if let Some(b) = before_id {
            rows.retain(|r| r.id < b);
        }
        rows.truncate(c.history_items);
        rows.reverse();
        Ok(rows.into_iter().map(|r| r.final_text).collect())
    }

    // ------------------------------------------------------------------ fixup

    pub async fn fixup_audio(&self, audio: &Audio, ctx: &WindowCtx, target: Option<i64>) -> Result<FixupResult> {
        let trace = Trace::current_or_start(&self.cfg, "fixup");
        if let Some(t) = &trace {
            t.audio("audio.wav", audio);
        }
        let run = async {
            let audio = if self.cfg.recorder.trim_silence { trim_silence(audio) } else { audio.clone() };
            let terms = self.with_dict(|d| d.canonical_list());
            let asr = self.asr.transcribe(&audio, &terms).await?;
            if asr.text.trim().is_empty() {
                return Err(anyhow!("no speech recognized in the fixup comment"));
            }
            self.fixup_text(&asr.text, ctx, target).await
        };
        let r = Trace::scope(trace.clone(), run).await;
        finish_trace(trace.as_deref(), ctx, &r);
        r
    }

    pub async fn fixup_text(&self, comment_raw: &str, ctx: &WindowCtx, target: Option<i64>) -> Result<FixupResult> {
        let trace = Trace::current_or_start(&self.cfg, "fixup");
        let mut r = Trace::scope(trace.clone(), self.fixup_text_inner(comment_raw, ctx, target)).await;
        if let Ok(res) = &mut r {
            res.debug_dir = trace.as_ref().map(|t| t.dir.clone());
        }
        finish_trace(trace.as_deref(), ctx, &r);
        r
    }

    async fn fixup_text_inner(&self, comment_raw: &str, ctx: &WindowCtx, target: Option<i64>) -> Result<FixupResult> {
        if let Some(why) = self.fixup_unavailable() {
            return Err(anyhow!("fixup is not available: {why}"));
        }
        let prev = self
            .with_db(|db| match target {
                Some(id) => db.dictation(id),
                None => db.latest_dictation(),
            })?
            .ok_or_else(|| anyhow!("no previous dictation to fix"))?;
        let previous_inserted = if prev.inserted_text.is_empty() { prev.final_text.clone() } else { prev.inserted_text.clone() };
        let prev_cands = describe_candidates(&prev.annotations);
        let comment_ann = self.with_dict(|d| d.annotate(comment_raw));
        let comment_cands = describe_candidates(&serde_json::to_value(&comment_ann.spans)?);
        let recent = self.recent_context(&prev.bucket, Some(prev.id))?;
        let input = FixupInput {
            app_id: &prev.app_id,
            window_title: &prev.window_title,
            recent: &recent,
            previous_raw: &prev.raw_text,
            previous_final: previous_inserted.trim_end(),
            previous_candidates: &prev_cands,
            comment_raw,
            comment_candidates: &comment_cands,
        };
        let tb = EngineToolbox { engine: self, dictation_id: prev.id };
        let outcome = fixup::run(&self.llm, &self.cfg.llm.fixup, &input, &tb).await.context("fixup agent")?;
        let text = outcome.text.trim().to_string();
        let d = Dictation {
            created_at: Utc::now(),
            kind: "fixup".into(),
            parent_id: Some(prev.id),
            window_id: ctx.window_id.or(prev.window_id),
            app_id: if ctx.app_id.is_empty() { prev.app_id.clone() } else { ctx.app_id.clone() },
            window_title: prev.window_title.clone(),
            bucket: prev.bucket.clone(),
            asr_backend: prev.asr_backend.clone(),
            raw_text: prev.raw_text.clone(),
            annotations: prev.annotations.clone(),
            llm_text: Some(text.clone()),
            final_text: text.clone(),
            changes: json!({"explanation": outcome.explanation, "learned": outcome.learned, "tools": outcome.tool_calls}),
            comment_text: comment_raw.to_string(),
            timings: json!({"turns": outcome.turns}),
            ..Default::default()
        };
        let id = self.with_db(|db| db.insert_dictation(&d))?;
        if let Ok(spans) = serde_json::from_value::<Vec<AnnotatedSpan>>(prev.annotations.clone()) {
            self.learn(pairs::fixup_votes(&prev.raw_text, &spans, &prev.final_text, &text));
        }
        Ok(FixupResult { id, target_id: prev.id, comment_raw: comment_raw.into(), previous_inserted, text, outcome, debug_dir: None })
    }

    // ------------------------------------------------------------- dictionary

    /// Store a term (DB + index + TOML view).
    pub fn save_term(&self, t: Term, actor: &str, dictation_id: Option<i64>) -> Result<(Term, bool)> {
        let _w = self.dict_writes.lock().unwrap_or_else(|e| e.into_inner());
        let (t, changed) = self.with_db(|db| db.upsert_term(t, actor, dictation_id))?;
        if changed {
            let pairs = self.with_db(|db| db.pairs_of(t.id))?;
            self.dict.write().unwrap_or_else(|e| e.into_inner()).upsert(t.clone(), pairs);
            self.write_toml_view();
        }
        Ok((t, changed))
    }

    pub fn delete_term(&self, id: i64, actor: &str) -> Result<Option<Term>> {
        let _w = self.dict_writes.lock().unwrap_or_else(|e| e.into_inner());
        let r = self.with_db(|db| db.delete_term(id, actor))?;
        if r.is_some() {
            self.dict.write().unwrap_or_else(|e| e.into_inner()).remove(id);
            self.write_toml_view();
        }
        Ok(r)
    }

    /// Rebuild the in-memory dictionary from the DB.
    pub fn reload_dictionary(&self) -> Result<()> {
        let _w = self.dict_writes.lock().unwrap_or_else(|e| e.into_inner());
        let (terms, pairs) = self.with_db(|db| Ok((db.terms()?, db.pairs()?)))?;
        let g2p = self.with_dict(|d| d.g2p().clone());
        let fresh = Dictionary::build(terms, pairs, g2p, &self.cfg);
        *self.dict.write().unwrap_or_else(|e| e.into_inner()) = fresh;
        Ok(())
    }

    /// Make a larger change in one transaction, then bring the index and the TOML view up to date.
    pub fn change_dictionary<T>(&self, f: impl FnOnce(&Db) -> Result<T>) -> Result<T> {
        let r = self.with_db(|db| db.exclusive(|| f(db)))?;
        self.reload_dictionary()?;
        self.write_toml_view();
        Ok(r)
    }

    pub fn write_toml_view(&self) {
        let path = self.cfg.dictionary_toml_path();
        if let Err(e) = self.with_db(|db| db.exclusive(|| dict::write_toml_view(db, &path))) {
            tracing::warn!("writing dictionary TOML view: {e:#}");
        }
    }

    /// Apply edits made to the TOML view. Returns a report when they changed something.
    pub fn sync_toml_if_changed(&self) -> Result<Option<dict::SyncReport>> {
        let path = self.cfg.dictionary_toml_path();
        let rep = self.with_db(|db| {
            if !dict::toml_edited(db, &path)? {
                return Ok(None);
            }
            db.exclusive(|| {
                // Another process may have been writing it just now.
                if !dict::toml_edited(db, &path)? {
                    return Ok(None);
                }
                let rep = dict::sync_toml(db, &path)?;
                dict::write_toml_view(db, &path)?;
                Ok(Some(rep))
            })
        })?;
        match rep {
            Some(rep) if !rep.is_empty() => {
                self.reload_dictionary()?;
                Ok(Some(rep))
            }
            _ => Ok(None),
        }
    }

    // ---------------------------------------------------------------- history

    pub fn history_sounds_like(&self, query: &str, limit: usize) -> Result<Vec<(f32, Dictation)>> {
        let rows = self.with_db(|db| db.scan_texts(3000))?;
        let g2p = self.with_dict(|d| d.g2p().clone());
        let mut hits: Vec<(f32, i64)> = Vec::new();
        for (id, raw, fin) in rows {
            let a = cheapspr_phonetics::best_window_match(g2p.as_ref(), query, &raw).map(|x| x.0).unwrap_or(0.0);
            let b = cheapspr_phonetics::best_window_match(g2p.as_ref(), query, &fin).map(|x| x.0).unwrap_or(0.0);
            let s = a.max(b);
            if s >= 0.7 {
                hits.push((s, id));
            }
        }
        hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(limit);
        self.with_db(|db| {
            let mut out = Vec::new();
            for (s, id) in hits {
                if let Some(d) = db.dictation(id)? {
                    out.push((s, d));
                }
            }
            Ok(out)
        })
    }
}

/// Write `result.json` (or `error.json`) with the window context into the trace folder.
fn finish_trace<T: Serialize>(trace: Option<&Trace>, ctx: &WindowCtx, r: &Result<T>) {
    let Some(t) = trace else { return };
    match r {
        Ok(v) => t.json("result.json", &json!({"context": ctx, "result": v})),
        Err(e) => t.json("error.json", &json!({"context": ctx, "error": format!("{e:#}")})),
    }
}

/// The model occasionally ends the "text" string with the brace that closes the JSON object.
fn strip_json_residue(raw: &str, text: &str) -> String {
    let mut t = text.trim();
    while let Some(rest) = t.strip_suffix(['}', '"']) {
        if raw.trim_end().ends_with(['}', '"']) {
            break;
        }
        t = rest.trim_end();
    }
    t.to_string()
}

/// Guard against the LLM answering instead of transcribing.
fn plausible_correction(raw: &str, corrected: &str) -> bool {
    let r = raw.chars().count();
    let c = corrected.trim().chars().count();
    if c == 0 {
        // Empty is fine for noise-like input, suspicious for real sentences.
        return raw.split_whitespace().count() <= 3;
    }
    c <= r * 2 + 40
}

/// Human/LLM-readable rendering of stored annotation spans.
fn describe_candidates(spans: &Value) -> String {
    let mut out = String::new();
    for s in spans.as_array().into_iter().flatten() {
        let text = s["text"].as_str().unwrap_or_default();
        let cands: Vec<String> = s["candidates"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|c| {
                format!(
                    "\"{}\" ({:.2}) — {}",
                    c["canonical"].as_str().unwrap_or_default(),
                    c["score"].as_f64().unwrap_or(0.0),
                    c["context"].as_str().unwrap_or_default()
                )
            })
            .collect();
        if !cands.is_empty() {
            out.push_str(&format!("- \"{}\" → {}\n", text, cands.join("; ")));
        }
    }
    out.trim_end().to_string()
}

fn dictation_json(d: &Dictation) -> Value {
    json!({
        "id": d.id,
        "time": d.created_at.to_rfc3339(),
        "kind": d.kind,
        "app": d.app_id,
        "window": d.window_title,
        "raw_asr": d.raw_text,
        "final": d.final_text,
        "comment": if d.comment_text.is_empty() { Value::Null } else { json!(d.comment_text) },
    })
}

fn term_json(t: &Term) -> Value {
    json!({
        "canonical": t.canonical,
        "sounds_like": t.sounds_like,
        "context": t.context,
        "langs": t.langs,
        "tags": t.tags,
        "uses": t.uses,
    })
}

struct EngineToolbox<'a> {
    engine: &'a Engine,
    dictation_id: i64,
}

impl Toolbox for EngineToolbox<'_> {
    fn search_history(&self, query: &str, mode: &str, limit: usize) -> Result<Value> {
        let rows: Vec<Value> = if mode == "sounds_like" {
            self.engine
                .history_sounds_like(query, limit)?
                .iter()
                .map(|(s, d)| {
                    let mut v = dictation_json(d);
                    v["similarity"] = json!((s * 100.0).round() / 100.0);
                    v
                })
                .collect()
        } else {
            self.engine.with_db(|db| db.search_text(query, limit))?.iter().map(dictation_json).collect()
        };
        Ok(json!({"results": rows}))
    }

    fn query_dictionary(&self, query: &str, mode: &str, limit: usize) -> Result<Value> {
        let rows: Vec<Value> = if mode == "sounds_like" && !query.trim().is_empty() {
            self.engine.with_dict(|d| {
                d.sounds_like(query, limit)
                    .iter()
                    .map(|(t, s, form)| {
                        let mut v = term_json(t);
                        v["similarity"] = json!((s * 100.0).round() / 100.0);
                        v["matched_form"] = json!(form);
                        v
                    })
                    .collect()
            })
        } else {
            self.engine.with_dict(|d| d.text_search(query, limit).iter().map(term_json).collect())
        };
        Ok(json!({"terms": rows, "total_terms": self.engine.with_dict(|d| d.len())}))
    }

    fn upsert_term(&self, u: UpsertInput) -> Result<Value> {
        let canonical = u.canonical.trim();
        if canonical.is_empty() {
            return Err(anyhow!("canonical must not be empty"));
        }
        let existing = self.engine.with_db(|db| db.term_by_canonical(canonical))?;
        let is_new = existing.is_none();
        let mut t = existing.unwrap_or_else(|| {
            let mut t = Term::new(canonical);
            t.source = "fixup".into();
            t
        });
        t.merge(u.sounds_like.clone(), &u.context, u.langs, u.tags);
        let (t, changed) = self.engine.save_term(t, "fixup", Some(self.dictation_id))?;
        let taught = u.sounds_like.iter().map(|s| exact_key(s)).filter(|h| !h.is_empty() && *h != exact_key(&t.canonical));
        self.engine.learn(taught.map(|heard| (Pair { term_id: t.id, heard }, Vote::FixupAccept)).collect());
        if changed {
            let variants = if t.sounds_like.is_empty() { String::new() } else { format!(" ← {}", t.sounds_like.join(", ")) };
            let verb = if is_new { "Learned" } else { "Updated" };
            self.engine.notify(&format!("{verb}: {}", t.canonical), &format!("{}{}", t.context, variants));
        }
        Ok(json!({"ok": true, "created": is_new, "changed": changed, "term": term_json(&t)}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_naming() {
        let mut c = WindowCtx { window_id: Some(7), app_id: "kitty".into(), ..Default::default() };
        assert_eq!(c.bucket(), "win:7");
        c.window_id = None;
        assert_eq!(c.bucket(), "app:kitty");
        c.bucket_override = Some("api".into());
        assert_eq!(c.bucket(), "api");
    }

    #[test]
    fn plausibility() {
        assert!(plausible_correction("spotkanie o wu pe en", "Spotkanie o VPN."));
        assert!(!plausible_correction("what is rust", &"Rust is a systems programming language. ".repeat(5)));
        assert!(plausible_correction("yyy", ""));
        assert!(!plausible_correction("to jest bardzo długie zdanie które coś znaczy", ""));
    }
}

#[cfg(test)]
mod residue_tests {
    use super::strip_json_residue;

    #[test]
    fn strips_trailing_brace_not_in_raw() {
        assert_eq!(strip_json_residue("To jest test.", "To jest test.}"), "To jest test.");
        assert_eq!(strip_json_residue("a", "a\"}"), "a");
        assert_eq!(strip_json_residue("map {x}", "map {x}"), "map {x}");
        assert_eq!(strip_json_residue("ok", "ok"), "ok");
    }
}
