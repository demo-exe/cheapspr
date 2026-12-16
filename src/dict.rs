//! Stage 2: the user dictionary with its phonetic index, plus the editable TOML view.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use cheapspr_phonetics::{G2p, Lang, MatchOptions, PhoneticIndex};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::db::{Db, Term};
use crate::pairs::{penalty, Pair, PairStat};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotatedCandidate {
    pub term_id: i64,
    pub canonical: String,
    pub context: String,
    pub score: f32,
    pub matched_form: String,
    pub span_ipa: String,
    pub form_ipa: String,
    pub exact: bool,
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotatedSpan {
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub candidates: Vec<AnnotatedCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Annotation {
    pub spans: Vec<AnnotatedSpan>,
    /// Text after applying `force = true` replacements (equals the input when none apply).
    pub forced_text: String,
}

impl Annotation {
    pub fn term_ids(&self) -> Vec<i64> {
        let mut v: Vec<i64> = self.spans.iter().flat_map(|s| s.candidates.iter().map(|c| c.term_id)).collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

pub fn parse_langs(langs: &[String]) -> Vec<Lang> {
    langs
        .iter()
        .filter_map(|l| match l.trim().to_ascii_lowercase().as_str() {
            "pl" | "polish" => Some(Lang::Pl),
            "en" | "english" => Some(Lang::En),
            _ => None,
        })
        .collect()
}

pub fn make_g2p(cfg: &Config) -> Arc<dyn G2p> {
    match cfg.dictionary.g2p.as_str() {
        "rules" => Arc::new(cheapspr_phonetics::RulesG2p),
        "espeak" => match cheapspr_phonetics::EspeakG2p::detect() {
            Some(_) => cheapspr_phonetics::default_g2p(),
            None => {
                tracing::warn!("dictionary.g2p = \"espeak\" but espeak-ng was not found; using rules");
                Arc::new(cheapspr_phonetics::RulesG2p)
            }
        },
        _ => cheapspr_phonetics::default_g2p(),
    }
}

pub struct Dictionary {
    terms: HashMap<i64, Term>,
    index: PhoneticIndex,
    g2p: Arc<dyn G2p>,
    opts: MatchOptions,
    /// Accept/reject balance of suggestions: term id → heard words → balance.
    balances: HashMap<i64, HashMap<String, i64>>,
}

impl Dictionary {
    pub fn build(terms: Vec<Term>, pairs: Vec<PairStat>, g2p: Arc<dyn G2p>, cfg: &Config) -> Dictionary {
        let mut index = PhoneticIndex::new(g2p.clone());
        let mut map = HashMap::new();
        let forms: Vec<String> = terms.iter().flat_map(Term::forms).collect();
        index.prepare(forms.iter().map(String::as_str));
        for t in terms {
            index.insert(t.id, &t.forms(), &parse_langs(&t.langs));
            map.insert(t.id, t);
        }
        let d = &cfg.dictionary;
        let opts = MatchOptions {
            threshold: d.threshold,
            max_window: d.max_window,
            max_candidates_per_span: d.max_candidates_per_span,
            max_spans: d.max_spans,
        };
        let mut dict = Dictionary { terms: map, index, g2p, opts, balances: HashMap::new() };
        for p in pairs {
            dict.set_balance(Pair { term_id: p.term_id, heard: p.heard }, p.balance);
        }
        dict
    }

    pub fn load(db: &Db, cfg: &Config) -> Result<Dictionary> {
        Ok(Self::build(db.terms()?, db.pairs()?, make_g2p(cfg), cfg))
    }

    /// See `PhoneticIndex::prepare`.
    pub fn prepare<'a>(&self, texts: impl IntoIterator<Item = &'a str>) {
        self.index.prepare(texts);
    }

    pub fn set_balance(&mut self, pair: Pair, balance: i64) {
        self.balances.entry(pair.term_id).or_default().insert(pair.heard, balance);
    }

    fn penalty(&self, term_id: i64, heard: &str) -> f32 {
        if self.terms.get(&term_id).is_some_and(|t| t.force) {
            return 0.0;
        }
        self.balances.get(&term_id).and_then(|m| m.get(heard)).map_or(0.0, |b| penalty(*b))
    }

    /// Whether `heard` on its own still gets the term as a suggestion.
    pub fn suggests(&self, heard: &str, term_id: i64) -> bool {
        self.annotate(heard).spans.iter().any(|s| s.text == heard && s.candidates.iter().any(|c| c.term_id == term_id))
    }

    pub fn g2p(&self) -> &Arc<dyn G2p> {
        &self.g2p
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn get(&self, id: i64) -> Option<&Term> {
        self.terms.get(&id)
    }

    pub fn all(&self) -> Vec<&Term> {
        let mut v: Vec<&Term> = self.terms.values().collect();
        v.sort_by_key(|t| t.canonical.to_lowercase());
        v
    }

    pub fn canonical_list(&self) -> Vec<String> {
        let mut v: Vec<(i64, String)> = self.terms.values().map(|t| (t.uses, t.canonical.clone())).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.0));
        v.into_iter().map(|x| x.1).collect()
    }

    pub fn upsert(&mut self, t: Term, pairs: Vec<PairStat>) {
        self.balances.insert(t.id, pairs.into_iter().map(|p| (p.heard, p.balance)).collect());
        self.index.remove(t.id);
        self.index.insert(t.id, &t.forms(), &parse_langs(&t.langs));
        self.terms.insert(t.id, t);
    }

    pub fn remove(&mut self, id: i64) {
        self.index.remove(id);
        self.terms.remove(&id);
        self.balances.remove(&id);
    }

    pub fn annotate(&self, text: &str) -> Annotation {
        if text.trim().is_empty() || self.terms.is_empty() {
            return Annotation { spans: vec![], forced_text: text.to_string() };
        }
        let spans: Vec<AnnotatedSpan> = self
            .index
            .find_with_penalty(text, &self.opts, |id, heard| self.penalty(id, heard))
            .into_iter()
            .map(|s| AnnotatedSpan {
                byte_start: s.byte_start,
                byte_end: s.byte_end,
                text: s.text,
                candidates: s
                    .candidates
                    .into_iter()
                    .filter_map(|c| {
                        let t = self.terms.get(&c.term_id)?;
                        Some(AnnotatedCandidate {
                            term_id: c.term_id,
                            canonical: t.canonical.clone(),
                            context: t.context.clone(),
                            score: c.score,
                            matched_form: c.matched_form,
                            span_ipa: c.span_ipa,
                            form_ipa: c.form_ipa,
                            exact: c.exact,
                            force: t.force,
                        })
                    })
                    .collect(),
            })
            .filter(|s| !s.candidates.is_empty())
            .collect();

        // Forced replacements: top candidate is a `force` term and the match is strong.
        let mut forced = text.to_string();
        let mut reps: Vec<(usize, usize, String)> = spans
            .iter()
            .filter_map(|s| {
                let c = s.candidates.first()?;
                (c.force && (c.exact || c.score >= 0.9) && s.text != c.canonical)
                    .then(|| (s.byte_start, s.byte_end, c.canonical.clone()))
            })
            .collect();
        reps.sort_by_key(|r| std::cmp::Reverse(r.0));
        let mut last_start = usize::MAX;
        for (a, b, rep) in reps {
            if b <= last_start && b <= forced.len() && forced.is_char_boundary(a) && forced.is_char_boundary(b) {
                forced.replace_range(a..b, &rep);
                last_start = a;
            }
        }
        Annotation { spans, forced_text: forced }
    }

    /// Sounds-like lookup of a phrase.
    pub fn sounds_like(&self, query: &str, limit: usize) -> Vec<(Term, f32, String)> {
        self.index
            .search(query, limit)
            .into_iter()
            .filter_map(|h| self.terms.get(&h.term_id).map(|t| (t.clone(), h.score, h.matched_form)))
            .collect()
    }

    /// Plain text lookup over canonical, variants, context and tags.
    pub fn text_search(&self, query: &str, limit: usize) -> Vec<Term> {
        let q = query.to_lowercase();
        let words: Vec<&str> = q.split_whitespace().collect();
        let mut scored: Vec<(usize, &Term)> = self
            .terms
            .values()
            .filter_map(|t| {
                let hay = format!(
                    "{} {} {} {}",
                    t.canonical.to_lowercase(),
                    t.sounds_like.join(" ").to_lowercase(),
                    t.context.to_lowercase(),
                    t.tags.join(" ").to_lowercase()
                );
                let hits = words.iter().filter(|w| hay.contains(**w)).count();
                (hits > 0 || words.is_empty()).then_some((hits, t))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.uses.cmp(&a.1.uses)));
        scored.into_iter().take(limit).map(|x| x.1.clone()).collect()
    }
}

// ----------------------------------------------------------------- TOML view

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct TomlFile {
    #[serde(default, rename = "term")]
    terms: Vec<TomlTerm>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct TomlTerm {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<i64>,
    canonical: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    sounds_like: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    context: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    langs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tags: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    force: bool,
}

const TOML_HEADER: &str = "\
# cheapspr dictionary.
# Edit freely; the daemon picks up changes (or run `cheapspr dict sync`).
# Keep `id` lines intact for existing terms; new terms need no id. Deleting a block deletes the term.
#
# [[term]]
# canonical = \"VPN\"                       # the correct spelling
# sounds_like = [\"wu pe en\", \"VBN\"]       # optional: known mishearings / pronunciations
# context = \"Virtual Private Network\" # what it means; the LLM uses this to judge
# langs = [\"en\", \"pl\"]                    # optional: which language readings apply (default both)
# tags = [\"project\"]
# force = false                           # true = always replace strong matches without asking the LLM

";

pub fn export_toml(terms: &[Term]) -> Result<String> {
    let file = TomlFile {
        terms: terms
            .iter()
            .map(|t| TomlTerm {
                id: Some(t.id),
                canonical: t.canonical.clone(),
                sounds_like: t.sounds_like.clone(),
                context: t.context.clone(),
                langs: t.langs.clone(),
                tags: t.tags.clone(),
                force: t.force,
            })
            .collect(),
    };
    Ok(format!("{TOML_HEADER}{}", toml::to_string_pretty(&file)?))
}

fn parse_toml(text: &str) -> Result<Vec<TomlTerm>> {
    let f: TomlFile = toml::from_str(text)?;
    Ok(f.terms)
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct SyncReport {
    pub added: usize,
    pub updated: usize,
    pub deleted: usize,
}

impl SyncReport {
    pub fn is_empty(&self) -> bool {
        self.added + self.updated + self.deleted == 0
    }
}

impl std::fmt::Display for SyncReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} added, {} updated, {} deleted", self.added, self.updated, self.deleted)
    }
}

fn toml_to_term(tt: &TomlTerm, base: Option<&Term>) -> Term {
    let mut t = base.cloned().unwrap_or_else(|| Term::new(&tt.canonical));
    t.canonical = tt.canonical.trim().to_string();
    t.sounds_like = tt.sounds_like.clone();
    t.context = tt.context.clone();
    t.langs = tt.langs.clone();
    t.tags = tt.tags.clone();
    t.force = tt.force;
    t
}

/// Merge terms from a TOML file into the DB. Only adds: existing terms keep their note, mishearings,
/// languages and tags.
pub fn import_toml(db: &Db, text: &str, actor: &str) -> Result<SyncReport> {
    let mut rep = SyncReport::default();
    for tt in parse_toml(text)? {
        let base = db.term_by_canonical(&tt.canonical)?;
        let existed = base.is_some();
        let mut t = base.unwrap_or_else(|| Term::new(&tt.canonical));
        let context = if t.context.is_empty() { tt.context.as_str() } else { "" };
        t.merge(tt.sounds_like, context, tt.langs, tt.tags);
        t.force |= tt.force;
        let (_, changed) = db.upsert_term(t, actor, None)?;
        if changed {
            if existed {
                rep.updated += 1
            } else {
                rep.added += 1
            }
        }
    }
    Ok(rep)
}

/// Make the DB match the TOML file exactly (adds, updates and deletes).
pub fn sync_toml(db: &Db, path: &Path) -> Result<SyncReport> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    apply_toml(db, &text, None).with_context(|| format!("applying {}", path.display()))
}

/// Make the DB match an edited dictionary. With `base`, the text the edit started from, only the
/// differences to it are applied, so that changes made during the edit survive.
pub fn apply_toml(db: &Db, text: &str, base: Option<&str>) -> Result<SyncReport> {
    let wanted = parse_toml(text)?;
    let started_from = base.map(parse_toml).transpose()?;
    let current = db.terms()?;
    let mut rep = SyncReport::default();
    let mut keep: Vec<i64> = Vec::new();
    for tt in &wanted {
        if tt.canonical.trim().is_empty() {
            continue;
        }
        if started_from.as_ref().is_some_and(|b| b.contains(tt)) {
            keep.extend(tt.id);
            continue;
        }
        let base = match tt.id {
            Some(id) => current.iter().find(|t| t.id == id).cloned(),
            None => db.term_by_canonical(&tt.canonical)?,
        };
        let existed = base.is_some();
        let (t, changed) = db.upsert_term(toml_to_term(tt, base.as_ref()), "toml", None)?;
        keep.push(t.id);
        if changed {
            if existed {
                rep.updated += 1
            } else {
                rep.added += 1
            }
        }
    }
    for t in current {
        let was_there = started_from.as_ref().is_none_or(|b| b.iter().any(|x| x.id == Some(t.id)));
        if was_there && !keep.contains(&t.id) {
            db.delete_term(t.id, "toml")?;
            rep.deleted += 1;
        }
    }
    Ok(rep)
}

const VIEW_KEY: &str = "toml_view";

/// Whether the TOML view has been edited since cheapspr last wrote it.
pub fn toml_edited(db: &Db, path: &Path) -> Result<bool> {
    let Ok(text) = std::fs::read_to_string(path) else { return Ok(false) };
    Ok(db.meta(VIEW_KEY)?.as_deref() != Some(text.as_str()))
}

/// Call inside `Db::exclusive`: other processes compare the file with the stored copy.
pub fn write_toml_view(db: &Db, path: &Path) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let text = export_toml(&db.terms()?)?;
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, &text)?;
    std::fs::rename(&tmp, path)?;
    db.set_meta(VIEW_KEY, &text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_pair_disappears_alone() {
        let mut cfg = Config::default();
        cfg.dictionary.g2p = "rules".into();
        let mut t = Term::new("Orca");
        t.id = 1;
        let mut d = Dictionary::build(vec![t], vec![], make_g2p(&cfg), &cfg);
        let score = |d: &Dictionary, w: &str| {
            let a = d.annotate(&format!("does the {w} with"));
            a.spans.first().map(|s| (s.text.clone(), s.candidates[0].score))
        };
        let pair = || Pair { term_id: 1, heard: "orka".into() };
        let (text, before) = score(&d, "orka").unwrap();
        assert_eq!(text, "orka");
        let other = score(&d, "orko").unwrap();
        d.set_balance(pair(), 2);
        assert!((before - score(&d, "orka").unwrap().1 - 0.06).abs() < 1e-4);
        d.set_balance(pair(), 20);
        // nor does a longer span around it take its place
        assert_eq!(score(&d, "orka"), None);
        assert_eq!(score(&d, "orko").unwrap(), other);
        assert!(!d.suggests("orka", 1) && d.suggests("orko", 1));
    }

    #[test]
    fn only_outside_edits_count_and_import_merges() {
        let dir = std::env::temp_dir().join(format!("cheapspr-view-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let view = dir.join("view.toml");
        let db = Db::open_in_memory().unwrap();
        assert!(!toml_edited(&db, &view).unwrap());
        let mut t = Term::new("Ansible");
        t.merge(vec!["ann sible".into()], "automation", vec![], vec!["infra".into()]);
        db.upsert_term(t, "user", None).unwrap();
        write_toml_view(&db, &view).unwrap();
        // a term saved by another process whose view is not written yet
        db.upsert_term(Term::new("Nginx"), "user", None).unwrap();
        assert!(!toml_edited(&db, &view).unwrap());
        std::fs::write(&view, std::fs::read_to_string(&view).unwrap() + "\n").unwrap();
        assert!(toml_edited(&db, &view).unwrap());

        let import = "[[term]]\ncanonical = \"ansible\"\nsounds_like = [\"Ann sible\", \"and cyble\"]\ncontext = \"other\"\n";
        let rep = import_toml(&db, import, "import").unwrap();
        assert_eq!((rep.added, rep.updated), (0, 1));
        let t = db.term_by_canonical("Ansible").unwrap().unwrap();
        assert_eq!((t.canonical.as_str(), t.context.as_str()), ("Ansible", "automation"));
        assert_eq!((t.sounds_like, t.tags), (vec!["ann sible".to_string(), "and cyble".into()], vec!["infra".to_string()]));
        assert!(import_toml(&db, import, "import").unwrap().is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn applying_an_edit_keeps_what_changed_meanwhile() {
        let db = Db::open_in_memory().unwrap();
        for c in ["Ansible", "Nginx", "Loki"] {
            db.upsert_term(Term::new(c), "user", None).unwrap();
        }
        let base = export_toml(&db.terms().unwrap()).unwrap();
        // learned while the editor was open
        db.upsert_term(Term::new("Haiku"), "fixup", None).unwrap();
        let mut loki = db.term_by_canonical("Loki").unwrap().unwrap();
        loki.context = "logs".into();
        db.upsert_term(loki, "fixup", None).unwrap();
        let edited: Vec<&str> = base.split("[[term]]").filter(|b| !b.contains("\"Nginx\"")).collect();
        let edited = edited.join("[[term]]").replace("\"Ansible\"", "\"Puppet\"");
        let rep = apply_toml(&db, &edited, Some(&base)).unwrap();
        assert_eq!((rep.added, rep.updated, rep.deleted), (0, 1, 1));
        let names: Vec<String> = db.terms().unwrap().into_iter().map(|t| t.canonical).collect();
        assert_eq!(names, ["Haiku", "Loki", "Puppet"]);
        assert_eq!(db.term_by_canonical("Loki").unwrap().unwrap().context, "logs");
    }

    #[test]
    fn toml_roundtrip_and_sync() {
        let db = Db::open_in_memory().unwrap();
        let mut t = Term::new("VPN");
        t.sounds_like = vec!["wu pe en".into()];
        t.context = "project".into();
        db.upsert_term(t, "user", None).unwrap();
        db.upsert_term(Term::new("Tomasz"), "user", None).unwrap();
        let text = export_toml(&db.terms().unwrap()).unwrap();
        let dir = std::env::temp_dir().join(format!("cheapspr-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("d.toml");
        // remove Tomasz, add Szymon, edit VPN
        let edited = text
            .replace("context = \"project\"", "context = \"Virtual Private Network\"")
            .split("[[term]]")
            .filter(|b| !b.contains("Tomasz"))
            .collect::<Vec<_>>()
            .join("[[term]]")
            + "\n[[term]]\ncanonical = \"Szymon\"\n";
        std::fs::write(&p, edited).unwrap();
        let rep = sync_toml(&db, &p).unwrap();
        assert_eq!((rep.added, rep.updated, rep.deleted), (1, 1, 1), "{rep:?}");
        let vpn = db.term_by_canonical("vpn").unwrap().unwrap();
        assert_eq!(vpn.context, "Virtual Private Network");
        std::fs::remove_dir_all(dir).ok();
    }
}
