//! SQLite storage: dictionary terms (+ change log) and dictation history (+ FTS5).

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use cheapspr_phonetics::tokenize::exact_key;
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};

use crate::pairs::{self, Pair, PairStat, Vote};

const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS terms (
    id INTEGER PRIMARY KEY,
    canonical TEXT NOT NULL,
    langs TEXT NOT NULL DEFAULT '[]',
    sounds_like TEXT NOT NULL DEFAULT '[]',
    context TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    force INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'user',
    uses INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS terms_canonical ON terms(canonical COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS term_log (
    id INTEGER PRIMARY KEY,
    term_id INTEGER,
    action TEXT NOT NULL,           -- add | update | delete | revert
    actor TEXT NOT NULL,            -- user | fixup | import | toml
    dictation_id INTEGER,
    before_json TEXT,
    after_json TEXT,
    note TEXT NOT NULL DEFAULT '',
    at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dictations (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,             -- dictate | fixup | api | cli
    parent_id INTEGER,              -- fixup: the dictation being corrected
    window_id INTEGER,
    app_id TEXT NOT NULL DEFAULT '',
    window_title TEXT NOT NULL DEFAULT '',
    bucket TEXT NOT NULL DEFAULT '',
    asr_backend TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL DEFAULT '',
    annotations TEXT NOT NULL DEFAULT '[]',
    llm_text TEXT,
    final_text TEXT NOT NULL DEFAULT '',
    changes TEXT NOT NULL DEFAULT '[]',
    comment_text TEXT NOT NULL DEFAULT '',
    inserted_text TEXT NOT NULL DEFAULT '',
    audio_secs REAL NOT NULL DEFAULT 0,
    timings TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS dictations_bucket ON dictations(bucket, created_at);
CREATE INDEX IF NOT EXISTS dictations_window ON dictations(window_id, created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS dictations_fts USING fts5(
    raw_text, final_text, comment_text,
    content='dictations', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS dictations_ai AFTER INSERT ON dictations BEGIN
  INSERT INTO dictations_fts(rowid, raw_text, final_text, comment_text) VALUES (new.id, new.raw_text, new.final_text, new.comment_text);
END;
CREATE TRIGGER IF NOT EXISTS dictations_ad AFTER DELETE ON dictations BEGIN
  INSERT INTO dictations_fts(dictations_fts, rowid, raw_text, final_text, comment_text) VALUES('delete', old.id, old.raw_text, old.final_text, old.comment_text);
END;
CREATE TRIGGER IF NOT EXISTS dictations_au AFTER UPDATE ON dictations BEGIN
  INSERT INTO dictations_fts(dictations_fts, rowid, raw_text, final_text, comment_text) VALUES('delete', old.id, old.raw_text, old.final_text, old.comment_text);
  INSERT INTO dictations_fts(rowid, raw_text, final_text, comment_text) VALUES (new.id, new.raw_text, new.final_text, new.comment_text);
END;
"#;

const PAIRS_SCHEMA: &str = r#"
CREATE TABLE term_pairs (
    term_id INTEGER NOT NULL REFERENCES terms(id) ON DELETE CASCADE,
    heard TEXT NOT NULL,            -- normalized ASR words the term was suggested for
    accepted INTEGER NOT NULL DEFAULT 0,
    rejected INTEGER NOT NULL DEFAULT 0,
    balance INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (term_id, heard)
) WITHOUT ROWID;
"#;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Term {
    #[serde(default)]
    pub id: i64,
    pub canonical: String,
    #[serde(default)]
    pub langs: Vec<String>,
    #[serde(default)]
    pub sounds_like: Vec<String>,
    #[serde(default)]
    pub context: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub force: bool,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default)]
    pub uses: i64,
}

fn default_source() -> String {
    "user".into()
}

impl Term {
    pub fn new(canonical: &str) -> Term {
        Term {
            id: 0,
            canonical: canonical.trim().to_string(),
            langs: vec![],
            sounds_like: vec![],
            context: String::new(),
            tags: vec![],
            force: false,
            source: default_source(),
            uses: 0,
        }
    }

    /// Add what is new. A non-empty `context` replaces the old one.
    pub fn merge(&mut self, sounds_like: Vec<String>, context: &str, langs: Vec<String>, tags: Vec<String>) {
        for s in sounds_like {
            let s = s.trim();
            let known = |x: &String| x.to_lowercase() == s.to_lowercase();
            if !s.is_empty() && !known(&self.canonical) && !self.sounds_like.iter().any(known) {
                self.sounds_like.push(s.to_string());
            }
        }
        if !context.trim().is_empty() {
            self.context = context.trim().to_string();
        }
        for (have, new) in [(&mut self.langs, langs), (&mut self.tags, tags)] {
            for x in new {
                if !have.contains(&x) {
                    have.push(x);
                }
            }
        }
    }

    /// Canonical form + variants, deduplicated case-insensitively.
    pub fn forms(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for f in std::iter::once(&self.canonical).chain(self.sounds_like.iter()) {
            let f = f.trim();
            if !f.is_empty() && !out.iter().any(|o| o.eq_ignore_ascii_case(f) || o.to_lowercase() == f.to_lowercase()) {
                out.push(f.to_string());
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Dictation {
    pub id: i64,
    pub created_at: DateTime<Utc>,
    pub kind: String,
    pub parent_id: Option<i64>,
    pub window_id: Option<i64>,
    pub app_id: String,
    pub window_title: String,
    pub bucket: String,
    pub asr_backend: String,
    pub raw_text: String,
    pub annotations: serde_json::Value,
    pub llm_text: Option<String>,
    pub final_text: String,
    pub changes: serde_json::Value,
    pub comment_text: String,
    pub inserted_text: String,
    pub audio_secs: f64,
    pub timings: serde_json::Value,
    pub error: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TermLogEntry {
    pub id: i64,
    pub term_id: Option<i64>,
    pub action: String,
    pub actor: String,
    pub dictation_id: Option<i64>,
    pub before: Option<Term>,
    pub after: Option<Term>,
    pub note: String,
    pub at: String,
}

pub struct Db {
    conn: Connection,
}

fn now() -> String {
    Utc::now().to_rfc3339()
}

fn json_vec(s: &str) -> Vec<String> {
    serde_json::from_str(s).unwrap_or_default()
}

fn term_from_row(r: &Row) -> rusqlite::Result<Term> {
    Ok(Term {
        id: r.get("id")?,
        canonical: r.get("canonical")?,
        langs: json_vec(&r.get::<_, String>("langs")?),
        sounds_like: json_vec(&r.get::<_, String>("sounds_like")?),
        context: r.get("context")?,
        tags: json_vec(&r.get::<_, String>("tags")?),
        force: r.get::<_, i64>("force")? != 0,
        source: r.get("source")?,
        uses: r.get("uses")?,
    })
}

fn dictation_from_row(r: &Row) -> rusqlite::Result<Dictation> {
    let created: String = r.get("created_at")?;
    let js = |s: String| serde_json::from_str(&s).unwrap_or(serde_json::Value::Null);
    Ok(Dictation {
        id: r.get("id")?,
        created_at: DateTime::parse_from_rfc3339(&created).map(|d| d.with_timezone(&Utc)).unwrap_or_default(),
        kind: r.get("kind")?,
        parent_id: r.get("parent_id")?,
        window_id: r.get("window_id")?,
        app_id: r.get("app_id")?,
        window_title: r.get("window_title")?,
        bucket: r.get("bucket")?,
        asr_backend: r.get("asr_backend")?,
        raw_text: r.get("raw_text")?,
        annotations: js(r.get("annotations")?),
        llm_text: r.get("llm_text")?,
        final_text: r.get("final_text")?,
        changes: js(r.get("changes")?),
        comment_text: r.get("comment_text")?,
        inserted_text: r.get("inserted_text")?,
        audio_secs: r.get("audio_secs")?,
        timings: js(r.get("timings")?),
        error: r.get("error")?,
    })
}

/// Turn free text into a safe FTS5 query: each word quoted, OR-ed together.
fn fts_query(q: &str) -> String {
    let words: Vec<String> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| format!("\"{}\"", w.replace('"', "")))
        .collect();
    words.join(" OR ")
}

impl Db {
    pub fn open(path: &Path) -> Result<Db> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Db> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Db> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(SCHEMA)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        let db = Db { conn };
        db.create_pairs().context("scoring past suggestions")?;
        Ok(db)
    }

    /// Create the pair scores if missing, filled in from the stored dictations.
    fn create_pairs(&self) -> Result<()> {
        const EXISTS: &str = "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'term_pairs')";
        if self.conn.query_row(EXISTS, [], |r| r.get(0))? {
            return Ok(());
        }
        self.exclusive(|| {
            // Another process may have done it while we waited for the lock.
            if self.conn.query_row(EXISTS, [], |r| r.get(0))? {
                return Ok(());
            }
            self.conn.execute_batch(PAIRS_SCHEMA)?;
            let mut st = self.conn.prepare("SELECT * FROM dictations WHERE error = '' ORDER BY id")?;
            let history: Vec<Dictation> = st.query_map([], dictation_from_row)?.collect::<rusqlite::Result<_>>()?;
            for (pair, vote) in pairs::replay(&history) {
                self.vote(&pair, vote)?;
            }
            Ok(())
        })
    }

    /// Run `f` in a transaction that other processes cannot write during. Does not nest.
    pub fn exclusive<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let r = f();
        self.conn.execute_batch(if r.is_ok() { "COMMIT" } else { "ROLLBACK" })?;
        r
    }

    pub fn meta(&self, key: &str) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0)).optional()?)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute("INSERT INTO meta(key, value) VALUES (?1, ?2) ON CONFLICT DO UPDATE SET value = ?2", [key, value])?;
        Ok(())
    }

    // ----------------------------------------------------------------- pairs

    /// Record the outcome of one suggestion. Returns the new balance, None if the term is gone.
    pub fn vote(&self, pair: &Pair, vote: Vote) -> Result<Option<i64>> {
        if self.term(pair.term_id)?.is_none() {
            return Ok(None);
        }
        let key = params![pair.term_id, pair.heard];
        let old: Option<i64> =
            self.conn.query_row("SELECT balance FROM term_pairs WHERE term_id = ?1 AND heard = ?2", key, |r| r.get(0)).optional()?;
        let balance = vote.apply(old.unwrap_or(0));
        let (acc, rej) = if vote.accepts() { (1, 0) } else { (0, 1) };
        self.conn.execute(
            "INSERT INTO term_pairs(term_id, heard, accepted, rejected, balance, updated_at) VALUES (?1,?2,?3,?4,?5,?6)
             ON CONFLICT DO UPDATE SET accepted = accepted + ?3, rejected = rejected + ?4, balance = ?5, updated_at = ?6",
            params![pair.term_id, pair.heard, acc, rej, balance, now()],
        )?;
        Ok(Some(balance))
    }

    fn query_pairs(&self, term_id: Option<i64>) -> Result<Vec<PairStat>> {
        let mut st = self.conn.prepare(
            "SELECT p.*, t.canonical FROM term_pairs p JOIN terms t ON t.id = p.term_id
             WHERE ?1 IS NULL OR p.term_id = ?1
             ORDER BY p.balance DESC, p.rejected DESC, p.heard",
        )?;
        let rows = st.query_map([term_id], |r| {
            Ok(PairStat {
                term_id: r.get("term_id")?,
                canonical: r.get("canonical")?,
                heard: r.get("heard")?,
                accepted: r.get("accepted")?,
                rejected: r.get("rejected")?,
                balance: r.get("balance")?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn pairs(&self) -> Result<Vec<PairStat>> {
        self.query_pairs(None)
    }

    pub fn pairs_of(&self, term_id: i64) -> Result<Vec<PairStat>> {
        self.query_pairs(Some(term_id))
    }

    /// Forget the scores of a term, for all heard words or just the given ones.
    pub fn reset_pairs(&self, term_id: i64, heard: Option<&str>) -> Result<usize> {
        Ok(self.conn.execute(
            "DELETE FROM term_pairs WHERE term_id = ?1 AND (?2 IS NULL OR heard = ?2)",
            params![term_id, heard.map(exact_key)],
        )?)
    }

    // ----------------------------------------------------------------- terms

    pub fn terms(&self) -> Result<Vec<Term>> {
        let mut st = self.conn.prepare("SELECT * FROM terms ORDER BY canonical COLLATE NOCASE")?;
        let rows = st.query_map([], term_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn term(&self, id: i64) -> Result<Option<Term>> {
        Ok(self.conn.query_row("SELECT * FROM terms WHERE id = ?1", [id], term_from_row).optional()?)
    }

    pub fn term_by_canonical(&self, canonical: &str) -> Result<Option<Term>> {
        Ok(self
            .conn
            .query_row("SELECT * FROM terms WHERE canonical = ?1 COLLATE NOCASE", [canonical.trim()], term_from_row)
            .optional()?)
    }

    #[allow(clippy::too_many_arguments)]
    fn log(&self, term_id: Option<i64>, action: &str, actor: &str, dictation_id: Option<i64>, before: Option<&Term>, after: Option<&Term>, note: &str) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO term_log(term_id, action, actor, dictation_id, before_json, after_json, note, at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                term_id,
                action,
                actor,
                dictation_id,
                before.map(|t| serde_json::to_string(t).unwrap()),
                after.map(|t| serde_json::to_string(t).unwrap()),
                note,
                now()
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Insert a new term or update the existing one with the same id (or same canonical when id == 0).
    /// Returns the stored term and whether anything changed.
    pub fn upsert_term(&self, mut t: Term, actor: &str, dictation_id: Option<i64>) -> Result<(Term, bool)> {
        t.canonical = t.canonical.trim().to_string();
        if t.canonical.is_empty() {
            return Err(anyhow!("term canonical form is empty"));
        }
        let existing = if t.id != 0 { self.term(t.id)? } else { self.term_by_canonical(&t.canonical)? };
        let ts = now();
        match existing {
            Some(old) => {
                t.id = old.id;
                t.uses = old.uses;
                if old == t {
                    return Ok((old, false));
                }
                self.conn.execute(
                    "UPDATE terms SET canonical=?2, langs=?3, sounds_like=?4, context=?5, tags=?6, force=?7, source=?8, updated_at=?9 WHERE id=?1",
                    params![
                        t.id,
                        t.canonical,
                        serde_json::to_string(&t.langs)?,
                        serde_json::to_string(&t.sounds_like)?,
                        t.context,
                        serde_json::to_string(&t.tags)?,
                        t.force as i64,
                        t.source,
                        ts
                    ],
                )?;
                if exact_key(&old.canonical) != exact_key(&t.canonical) {
                    self.reset_pairs(t.id, None)?;
                }
                // Teaching a mishearing overrides earlier rejections of it.
                for form in t.sounds_like.iter().filter(|f| !old.sounds_like.contains(f)) {
                    self.reset_pairs(t.id, Some(form))?;
                }
                self.log(Some(t.id), "update", actor, dictation_id, Some(&old), Some(&t), "")?;
                Ok((t, true))
            }
            None => {
                self.conn.execute(
                    "INSERT INTO terms(canonical, langs, sounds_like, context, tags, force, source, created_at, updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?8)",
                    params![
                        t.canonical,
                        serde_json::to_string(&t.langs)?,
                        serde_json::to_string(&t.sounds_like)?,
                        t.context,
                        serde_json::to_string(&t.tags)?,
                        t.force as i64,
                        t.source,
                        ts
                    ],
                )?;
                t.id = self.conn.last_insert_rowid();
                self.log(Some(t.id), "add", actor, dictation_id, None, Some(&t), "")?;
                Ok((t, true))
            }
        }
    }

    pub fn delete_term(&self, id: i64, actor: &str) -> Result<Option<Term>> {
        let Some(old) = self.term(id)? else { return Ok(None) };
        self.conn.execute("DELETE FROM terms WHERE id = ?1", [id])?;
        self.log(Some(id), "delete", actor, None, Some(&old), None, "")?;
        Ok(Some(old))
    }

    pub fn bump_term_uses(&self, ids: &[i64]) -> Result<()> {
        let ts = now();
        for id in ids {
            self.conn.execute("UPDATE terms SET uses = uses + 1, last_used_at = ?2 WHERE id = ?1", params![id, ts])?;
        }
        Ok(())
    }

    pub fn term_log(&self, limit: usize) -> Result<Vec<TermLogEntry>> {
        let mut st = self.conn.prepare("SELECT * FROM term_log ORDER BY id DESC LIMIT ?1")?;
        let rows = st.query_map([limit as i64], |r| {
            let b: Option<String> = r.get("before_json")?;
            let a: Option<String> = r.get("after_json")?;
            Ok(TermLogEntry {
                id: r.get("id")?,
                term_id: r.get("term_id")?,
                action: r.get("action")?,
                actor: r.get("actor")?,
                dictation_id: r.get("dictation_id")?,
                before: b.and_then(|s| serde_json::from_str(&s).ok()),
                after: a.and_then(|s| serde_json::from_str(&s).ok()),
                note: r.get("note")?,
                at: r.get("at")?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Undo one log entry: restore the `before` state (re-create, restore fields, or delete).
    pub fn revert_log(&self, log_id: i64) -> Result<String> {
        let entry = self
            .term_log(1_000_000)?
            .into_iter()
            .find(|e| e.id == log_id)
            .ok_or_else(|| anyhow!("no log entry {log_id}"))?;
        let msg = match (&entry.before, &entry.after) {
            (None, Some(after)) => {
                // was an add → delete
                let cur = self.term(after.id)?;
                if let Some(cur) = cur {
                    self.conn.execute("DELETE FROM terms WHERE id = ?1", [cur.id])?;
                    self.log(Some(cur.id), "revert", "user", None, Some(&cur), None, &format!("revert of log #{log_id}"))?;
                }
                format!("removed term {:?}", after.canonical)
            }
            (Some(before), _) => {
                let cur = self.term(before.id)?;
                let mut restored = before.clone();
                match cur {
                    Some(c) => {
                        restored.id = c.id;
                        self.conn.execute(
                            "UPDATE terms SET canonical=?2, langs=?3, sounds_like=?4, context=?5, tags=?6, force=?7, source=?8, updated_at=?9 WHERE id=?1",
                            params![
                                restored.id,
                                restored.canonical,
                                serde_json::to_string(&restored.langs)?,
                                serde_json::to_string(&restored.sounds_like)?,
                                restored.context,
                                serde_json::to_string(&restored.tags)?,
                                restored.force as i64,
                                restored.source,
                                now()
                            ],
                        )?;
                        self.log(Some(c.id), "revert", "user", None, Some(&c), Some(&restored), &format!("revert of log #{log_id}"))?;
                    }
                    None => {
                        self.conn.execute(
                            "INSERT INTO terms(id, canonical, langs, sounds_like, context, tags, force, source, created_at, updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?9)",
                            params![
                                restored.id,
                                restored.canonical,
                                serde_json::to_string(&restored.langs)?,
                                serde_json::to_string(&restored.sounds_like)?,
                                restored.context,
                                serde_json::to_string(&restored.tags)?,
                                restored.force as i64,
                                restored.source,
                                now()
                            ],
                        )?;
                        self.log(Some(restored.id), "revert", "user", None, None, Some(&restored), &format!("revert of log #{log_id}"))?;
                    }
                }
                format!("restored term {:?}", restored.canonical)
            }
            (None, None) => "nothing to revert".to_string(),
        };
        Ok(msg)
    }

    // ------------------------------------------------------------ dictations

    pub fn insert_dictation(&self, d: &Dictation) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO dictations(created_at, kind, parent_id, window_id, app_id, window_title, bucket, asr_backend, raw_text, annotations, llm_text, final_text, changes, comment_text, inserted_text, audio_secs, timings, error)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18)",
            params![
                d.created_at.to_rfc3339(),
                d.kind,
                d.parent_id,
                d.window_id,
                d.app_id,
                d.window_title,
                d.bucket,
                d.asr_backend,
                d.raw_text,
                d.annotations.to_string(),
                d.llm_text,
                d.final_text,
                d.changes.to_string(),
                d.comment_text,
                d.inserted_text,
                d.audio_secs,
                d.timings.to_string(),
                d.error
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn set_inserted_text(&self, id: i64, inserted: &str) -> Result<()> {
        self.conn.execute("UPDATE dictations SET inserted_text = ?2 WHERE id = ?1", params![id, inserted])?;
        Ok(())
    }

    pub fn dictation(&self, id: i64) -> Result<Option<Dictation>> {
        Ok(self.conn.query_row("SELECT * FROM dictations WHERE id = ?1", [id], dictation_from_row).optional()?)
    }

    pub fn latest_dictation(&self) -> Result<Option<Dictation>> {
        Ok(self
            .conn
            .query_row("SELECT * FROM dictations WHERE error = '' ORDER BY id DESC LIMIT 1", [], dictation_from_row)
            .optional()?)
    }

    /// Recent successful dictations in a bucket (same window), newest first.
    pub fn recent_in_bucket(&self, bucket: &str, since: DateTime<Utc>, limit: usize, exclude_id: Option<i64>) -> Result<Vec<Dictation>> {
        let mut st = self.conn.prepare(
            "SELECT * FROM dictations WHERE bucket = ?1 AND created_at >= ?2 AND error = '' AND final_text != '' AND id != ?4
               AND id NOT IN (SELECT parent_id FROM dictations WHERE parent_id IS NOT NULL)
             ORDER BY id DESC LIMIT ?3",
        )?;
        let rows = st.query_map(
            params![bucket, since.to_rfc3339(), limit as i64, exclude_id.unwrap_or(-1)],
            dictation_from_row,
        )?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn recent(&self, limit: usize) -> Result<Vec<Dictation>> {
        let mut st = self.conn.prepare("SELECT * FROM dictations ORDER BY id DESC LIMIT ?1")?;
        let rows = st.query_map([limit as i64], dictation_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn search_text(&self, query: &str, limit: usize) -> Result<Vec<Dictation>> {
        let q = fts_query(query);
        if q.is_empty() {
            return Ok(vec![]);
        }
        let mut st = self.conn.prepare(
            "SELECT d.* FROM dictations_fts f JOIN dictations d ON d.id = f.rowid
             WHERE dictations_fts MATCH ?1 ORDER BY bm25(dictations_fts) LIMIT ?2",
        )?;
        let rows = st.query_map(params![q, limit as i64], dictation_from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Iterate (id, raw_text, final_text) newest first, for phonetic scans.
    pub fn scan_texts(&self, max_rows: usize) -> Result<Vec<(i64, String, String)>> {
        let mut st = self
            .conn
            .prepare("SELECT id, raw_text, final_text FROM dictations WHERE error = '' ORDER BY id DESC LIMIT ?1")?;
        let rows = st.query_map([max_rows as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_crud_and_revert() {
        let db = Db::open_in_memory().unwrap();
        let mut t = Term::new("VPN");
        t.context = "virtual private network".into();
        let (t, changed) = db.upsert_term(t, "user", None).unwrap();
        assert!(changed && t.id > 0);
        let mut t2 = t.clone();
        t2.sounds_like.push("wu pe en".into());
        let (_, changed) = db.upsert_term(t2, "fixup", None).unwrap();
        assert!(changed);
        let log = db.term_log(10).unwrap();
        assert_eq!(log[0].action, "update");
        db.revert_log(log[0].id).unwrap();
        assert!(db.term(t.id).unwrap().unwrap().sounds_like.is_empty());
        db.revert_log(log[1].id).unwrap(); // revert the add
        assert!(db.term(t.id).unwrap().is_none());
    }

    #[test]
    fn pairs_are_filled_from_history_once() {
        let dir = std::env::temp_dir().join(format!("cheapspr-pairs-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let path = dir.join("t.db");
        let db = Db::open(&path).unwrap();
        let id = db.upsert_term(Term::new("Orca"), "user", None).unwrap().0.id;
        let ann = serde_json::json!([{"byte_start": 9, "byte_end": 13, "text": "work", "candidates": [
            {"term_id": id, "canonical": "Orca", "context": "", "score": 0.87, "matched_form": "Orca",
             "span_ipa": "", "form_ipa": "", "exact": false, "force": false}]}]);
        let d = |kind: &str, llm: Option<&str>, fin: &str, parent_id| Dictation {
            kind: kind.into(),
            raw_text: "does the work".into(),
            annotations: ann.clone(),
            llm_text: llm.map(Into::into),
            final_text: fin.into(),
            parent_id,
            ..Default::default()
        };
        db.insert_dictation(&d("cli", Some("Does the work"), "Does the work", None)).unwrap();
        db.insert_dictation(&d("dictate", None, "does the work", None)).unwrap();
        db.insert_dictation(&d("dictate", Some("Does the work"), "Does the work", None)).unwrap();
        let last = db.insert_dictation(&d("dictate", Some("Does the Orca"), "Does the Orca", None)).unwrap();
        db.insert_dictation(&d("fixup", Some("Does the work"), "Does the work", Some(last))).unwrap();
        db.conn.execute_batch("DROP TABLE term_pairs").unwrap();
        drop(db);
        for _ in 0..2 {
            let p = Db::open(&path).unwrap().pairs().unwrap();
            assert_eq!(p.len(), 1);
            // reject, accept, rejected by the fixup
            assert_eq!((p[0].heard.as_str(), p[0].accepted, p[0].rejected, p[0].balance), ("work", 1, 2, 5));
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn teaching_or_deleting_clears_pairs() {
        let db = Db::open_in_memory().unwrap();
        let mut t = db.upsert_term(Term::new("Orca"), "user", None).unwrap().0;
        for heard in ["work", "ork"] {
            db.vote(&Pair { term_id: t.id, heard: heard.into() }, Vote::Reject).unwrap();
        }
        t.sounds_like.push("Work".into());
        db.upsert_term(t.clone(), "user", None).unwrap();
        assert_eq!(db.pairs_of(t.id).unwrap().iter().map(|p| p.heard.clone()).collect::<Vec<_>>(), ["ork"]);
        db.delete_term(t.id, "user").unwrap();
        assert!(db.pairs().unwrap().is_empty());
        assert_eq!(db.vote(&Pair { term_id: t.id, heard: "ork".into() }, Vote::Reject).unwrap(), None);
    }

    #[test]
    fn dictation_fts() {
        let db = Db::open_in_memory().unwrap();
        let d = Dictation {
            created_at: Utc::now(),
            kind: "dictate".into(),
            bucket: "w1".into(),
            raw_text: "deploy na kuber netes".into(),
            final_text: "Deploy na Kubernetes.".into(),
            annotations: serde_json::json!([]),
            changes: serde_json::json!([]),
            timings: serde_json::json!({}),
            ..Default::default()
        };
        let id = db.insert_dictation(&d).unwrap();
        let r = db.search_text("kubernetes", 5).unwrap();
        assert_eq!(r[0].id, id);
        let recent = db.recent_in_bucket("w1", Utc::now() - chrono::Duration::minutes(5), 5, None).unwrap();
        assert_eq!(recent.len(), 1);
        // a fixup supersedes its parent in the context
        let fix = Dictation { kind: "fixup".into(), parent_id: Some(id), final_text: "Deploy na Kubernetes!".into(), ..d.clone() };
        let fid = db.insert_dictation(&fix).unwrap();
        let recent = db.recent_in_bucket("w1", Utc::now() - chrono::Duration::minutes(5), 5, None).unwrap();
        assert_eq!(recent.iter().map(|r| r.id).collect::<Vec<_>>(), vec![fid]);
    }
}
