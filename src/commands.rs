//! The `dict` and `history` commands. The CLI sends them to the daemon, which owns the database, and
//! runs them itself only when no daemon serves that database.

use std::fmt::Write;
use std::path::PathBuf;

use anyhow::{anyhow, bail, Context, Result};
use clap::Subcommand;
use serde::{Deserialize, Serialize};

use crate::db::Term;
use crate::dict;
use crate::engine::Engine;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Command {
    Dict(DictCmd),
    History(HistoryCmd),
}

#[derive(Debug, Clone, Subcommand, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictCmd {
    /// Add or update a term
    Add {
        canonical: String,
        /// Known mishearing / alternative pronunciation (repeatable)
        #[arg(short = 'l', long = "like")]
        like: Vec<String>,
        /// What the term means (the LLM uses this to judge)
        #[arg(short, long, default_value = "")]
        context: String,
        /// Languages: pl, en (repeatable; default both)
        #[arg(long = "lang")]
        langs: Vec<String>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        /// Always replace strong matches without asking the LLM
        #[arg(long)]
        force: bool,
    },
    /// Remove a term (by canonical spelling or id)
    Rm { term: String },
    /// List terms
    List {
        #[arg(long)]
        json: bool,
    },
    /// Search terms by text, or by sound with --sounds-like
    Search {
        query: String,
        #[arg(short, long)]
        sounds_like: bool,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Show which spans of a text sound like dictionary terms (stage 2 only)
    Match { text: String },
    /// Show how often suggestions were right, per heard words and term
    Pairs {
        #[arg(long)]
        json: bool,
    },
    /// Forget the suggestion scores of a term (for all heard words, or only the given ones)
    ResetPairs { term: String, heard: Option<String> },
    /// Show the phonetic readings of a word or phrase
    Phonemes { text: String },
    /// Merge terms from a TOML file
    Import {
        file: PathBuf,
        /// Contents of `file`, which the daemon may not be able to read.
        #[arg(skip)]
        text: String,
    },
    /// Write the dictionary as TOML (stdout or file)
    Export { file: Option<PathBuf> },
    /// Open the dictionary in $EDITOR and apply changes
    Edit,
    /// Apply an edited copy of the exported dictionary (`edit` sends this)
    #[command(skip)]
    Apply { base: String, text: String },
    /// Apply edits from the dictionary TOML view
    Sync,
    /// Show the change log
    Log {
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Undo one change-log entry
    Revert { log_id: i64 },
}

#[derive(Debug, Clone, Subcommand, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryCmd {
    /// Most recent dictations
    List {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Full-text search (or --sounds-like phonetic search)
    Search {
        query: String,
        #[arg(short, long)]
        sounds_like: bool,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Show one dictation in full
    Show { id: i64 },
}

impl Command {
    /// Run the command and return what it prints. Blocking.
    pub fn run(self, engine: &Engine) -> Result<String> {
        match self {
            Command::Dict(c) => run_dict(engine, c),
            Command::History(c) => run_history(engine, c),
        }
    }
}

impl DictCmd {
    fn writes(&self) -> bool {
        use DictCmd::*;
        matches!(self, Add { .. } | Rm { .. } | ResetPairs { .. } | Import { .. } | Apply { .. } | Sync | Revert { .. })
    }

    /// Whether the output depends on the `[dictionary]` settings.
    pub fn uses_matcher(&self) -> bool {
        matches!(self, DictCmd::Match { .. } | DictCmd::Pairs { .. } | DictCmd::Search { .. } | DictCmd::Phonemes { .. })
    }
}

fn find_term(engine: &Engine, key: &str) -> Result<Term> {
    let t = engine.with_db(|db| match key.parse::<i64>() {
        Ok(id) => db.term(id),
        Err(_) => db.term_by_canonical(key),
    })?;
    t.ok_or_else(|| anyhow!("no term {key:?}"))
}

fn run_dict(engine: &Engine, cmd: DictCmd) -> Result<String> {
    let mut out = String::new();
    macro_rules! outln {
        ($($a:tt)*) => {{ let _ = writeln!(out, $($a)*); }};
    }
    // A write replaces the TOML view, so take over edits that were not applied yet.
    let synced = if cmd.writes() {
        engine.sync_toml_if_changed().context("the dictionary file has edits that cannot be applied")?
    } else {
        None
    };
    match cmd {
        DictCmd::Add { canonical, like, context, langs, tags, force } => {
            let mut t = engine.with_db(|db| db.term_by_canonical(&canonical))?.unwrap_or_else(|| Term::new(&canonical));
            t.merge(like, &context, vec![], tags);
            if !langs.is_empty() {
                t.langs = langs;
            }
            if force {
                t.force = true;
            }
            let (t, changed) = engine.save_term(t, "user", None)?;
            outln!("{} #{} {}", if changed { "saved" } else { "unchanged" }, t.id, t.canonical);
        }
        DictCmd::Rm { term } => {
            let t = find_term(engine, &term)?;
            engine.delete_term(t.id, "user")?;
            outln!("removed #{} {}", t.id, t.canonical);
        }
        DictCmd::List { json } => {
            let terms = engine.with_db(|db| db.terms())?;
            if json {
                outln!("{}", serde_json::to_string_pretty(&terms)?);
            } else {
                for t in terms {
                    let like = if t.sounds_like.is_empty() { String::new() } else { format!(" ~ {}", t.sounds_like.join(", ")) };
                    outln!("#{:<4} {}{}  — {}", t.id, t.canonical, like, t.context);
                }
            }
        }
        DictCmd::Search { query, sounds_like, limit } => {
            if sounds_like {
                for (t, s, form) in engine.with_dict(|d| d.sounds_like(&query, limit)) {
                    outln!("{s:.2}  {} (via {form})  — {}", t.canonical, t.context);
                }
            } else {
                for t in engine.with_dict(|d| d.text_search(&query, limit)) {
                    outln!("#{:<4} {}  — {}", t.id, t.canonical, t.context);
                }
            }
        }
        DictCmd::Match { text } => {
            let ann = engine.with_dict(|d| d.annotate(&text));
            outln!("{}", serde_json::to_string_pretty(&ann)?);
        }
        DictCmd::Pairs { json } => {
            let pairs = engine.with_db(|db| db.pairs())?;
            if json {
                outln!("{}", serde_json::to_string_pretty(&pairs)?);
            } else {
                engine.with_dict(|d| d.prepare(pairs.iter().map(|p| p.heard.as_str())));
                for p in pairs {
                    let hidden = engine.with_dict(|d| !d.suggests(&p.heard, p.term_id));
                    outln!(
                        "{:<32} accepted {:<3} rejected {:<3} score -{:.2}{}",
                        format!("{} → {}", p.heard, p.canonical),
                        p.accepted,
                        p.rejected,
                        crate::pairs::penalty(p.balance),
                        if hidden { "  no longer suggested" } else { "" }
                    );
                }
            }
        }
        DictCmd::ResetPairs { term, heard } => {
            let t = find_term(engine, &term)?;
            let n = engine.change_dictionary(|db| db.reset_pairs(t.id, heard.as_deref()))?;
            outln!("reset {n} pair(s) of {}", t.canonical);
        }
        DictCmd::Phonemes { text } => {
            let g2p = engine.with_dict(|d| d.g2p().clone());
            for r in cheapspr_phonetics::phrase_readings(g2p.as_ref(), &text, &[]) {
                outln!("{:?}\t{:?}\t/{}/", r.lang, r.source, r.phones);
            }
        }
        DictCmd::Import { text, .. } => {
            let rep = engine.change_dictionary(|db| dict::import_toml(db, &text, "import"))?;
            outln!("{rep}");
        }
        DictCmd::Export { .. } => out.push_str(&engine.with_db(|db| dict::export_toml(&db.terms()?))?),
        DictCmd::Edit => bail!("`dict edit` runs in the client"),
        DictCmd::Apply { base, text } => {
            let rep = engine.change_dictionary(|db| dict::apply_toml(db, &text, Some(&base)))?;
            outln!("{rep}");
        }
        // Applied above, before the command.
        DictCmd::Sync => outln!("{}", synced.unwrap_or_default()),
        DictCmd::Log { limit } => {
            for e in engine.with_db(|db| db.term_log(limit))? {
                let name = e.after.as_ref().or(e.before.as_ref()).map(|t| t.canonical.clone()).unwrap_or_default();
                let detail = match (&e.before, &e.after) {
                    (Some(b), Some(a)) => describe_diff(b, a),
                    _ => String::new(),
                };
                outln!(
                    "#{:<5} {}  {:<7} {:<6} {}{}{}",
                    e.id,
                    &e.at[..19.min(e.at.len())],
                    e.action,
                    e.actor,
                    name,
                    detail,
                    e.dictation_id.map(|d| format!("  (dictation #{d})")).unwrap_or_default()
                );
            }
        }
        DictCmd::Revert { log_id } => {
            let msg = engine.change_dictionary(|db| db.revert_log(log_id))?;
            outln!("{msg}");
        }
    }
    Ok(out)
}

fn describe_diff(b: &Term, a: &Term) -> String {
    let mut parts = Vec::new();
    if b.canonical != a.canonical {
        parts.push(format!("renamed from {:?}", b.canonical));
    }
    let added: Vec<&String> = a.sounds_like.iter().filter(|x| !b.sounds_like.contains(x)).collect();
    if !added.is_empty() {
        parts.push(format!("+like {added:?}"));
    }
    if b.context != a.context {
        parts.push(format!("context {:?}", a.context));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join(", "))
    }
}

fn run_history(engine: &Engine, cmd: HistoryCmd) -> Result<String> {
    let mut out = String::new();
    macro_rules! outln {
        ($($a:tt)*) => {{ let _ = writeln!(out, $($a)*); }};
    }
    let line = |out: &mut String, d: &crate::db::Dictation, score: Option<f32>| {
        let s = score.map(|s| format!("{s:.2} ")).unwrap_or_default();
        let when = d.created_at.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M");
        let _ = writeln!(out, "#{:<5} {s}{when} [{}{}] {}", d.id, d.kind, if d.app_id.is_empty() { String::new() } else { format!(" {}", d.app_id) }, d.final_text);
    };
    match cmd {
        HistoryCmd::List { limit } => {
            for d in engine.with_db(|db| db.recent(limit))?.iter().rev() {
                line(&mut out, d, None);
            }
        }
        HistoryCmd::Search { query, sounds_like, limit } => {
            if sounds_like {
                for (s, d) in engine.history_sounds_like(&query, limit)? {
                    line(&mut out, &d, Some(s));
                }
            } else {
                for d in engine.with_db(|db| db.search_text(&query, limit))? {
                    line(&mut out, &d, None);
                }
            }
        }
        HistoryCmd::Show { id } => {
            let d = engine.with_db(|db| db.dictation(id))?.ok_or_else(|| anyhow!("no dictation #{id}"))?;
            outln!("{}", serde_json::to_string_pretty(&d)?);
        }
    }
    Ok(out)
}
