//! Phonetic index of dictionary terms and span matching over ASR output.

use crate::distance::{distance_bounded, score_from, weighted_len, MAX_SUFFIX};
use crate::g2p::{G2p, Reading, Source};
use crate::inventory::{Ph, Phones};
use crate::spell::token_readings_batch;
use crate::tokenize::{exact_key, tokenize, Token};
use crate::trie::{ScanParams, TermReading, TermStore};
use crate::Lang;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Options for [`PhoneticIndex::find`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct MatchOptions {
    /// Minimum similarity for a fuzzy candidate (exact matches always pass).
    pub threshold: f32,
    /// Maximum number of ASR tokens per window.
    pub max_window: usize,
    pub max_candidates_per_span: usize,
    pub max_spans: usize,
}

/// Default similarity threshold.
pub const DEFAULT_THRESHOLD: f32 = 0.72;

impl Default for MatchOptions {
    fn default() -> Self {
        MatchOptions {
            threshold: DEFAULT_THRESHOLD,
            max_window: 4,
            max_candidates_per_span: 3,
            max_spans: 20,
        }
    }
}

/// A span of the input text with candidate terms.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SpanMatch {
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub candidates: Vec<Candidate>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Candidate {
    pub term_id: i64,
    pub score: f32,
    pub matched_form: String,
    pub span_ipa: String,
    pub form_ipa: String,
    pub span_lang: Lang,
    pub form_lang: Lang,
    /// The span text equals a form (case-insensitive, whitespace/punctuation-normalized).
    pub exact: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SearchHit {
    pub term_id: i64,
    pub score: f32,
    pub matched_form: String,
}

/// Length ratio (weighted) below which a window/term pair is not compared.
const LEN_RATIO: f32 = 0.7;
/// Minimum number of phones of a term reading (and a window) for fuzzy matching.
const MIN_FUZZY_PHONES: usize = 3;
const MAX_FORM_READINGS: usize = 8;
const CACHE_LIMIT: usize = 50_000;

#[derive(Debug, Clone)]
struct TermEntry {
    forms: Vec<String>,
    keys: Vec<String>,
}

/// A phrase pronunciation built from per-token readings.
#[derive(Debug, Clone)]
pub(crate) struct Combo {
    pub phones: Vec<Ph>,
    pub lang: Lang,
    pub source: Source,
}

type TokReadings = [Vec<Reading>; 2];

fn li(l: Lang) -> usize {
    match l {
        Lang::Pl => 0,
        Lang::En => 1,
    }
}

fn norm_langs(langs: &[Lang]) -> Vec<Lang> {
    if langs.is_empty() {
        vec![Lang::Pl, Lang::En]
    } else {
        let mut v = Vec::new();
        for l in [Lang::Pl, Lang::En] {
            if langs.contains(&l) {
                v.push(l);
            }
        }
        v
    }
}

/// Build phrase readings for a window of tokens: per language the cartesian product
/// of token readings (bounded), plus — when `mixed` — code-switched combinations of
/// the tokens' primary readings for short windows.
pub(crate) fn combos(toks: &[&TokReadings], langs: &[Lang], mixed: bool, cap: usize) -> Vec<Combo> {
    let n = toks.len();
    let per_tok = if n <= 2 { 4 } else { 2 };
    let mut out: Vec<Combo> = Vec::new();
    let push = |out: &mut Vec<Combo>, c: Combo| {
        if !c.phones.is_empty() && !out.iter().any(|x| x.phones == c.phones) {
            out.push(c);
        }
    };
    fn pick(t: &TokReadings, l: Lang) -> &[Reading] {
        let own = &t[li(l)];
        if own.is_empty() {
            &t[1 - li(l)]
        } else {
            own
        }
    }
    for &lang in langs {
        let mut acc: Vec<(Vec<Ph>, Option<Source>)> = vec![(Vec::new(), None)];
        for t in toks {
            let rs = pick(t, lang);
            if rs.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(acc.len() * rs.len().min(per_tok));
            'outer: for (a, sa) in &acc {
                for r in rs.iter().take(per_tok) {
                    let mut v = a.clone();
                    v.extend_from_slice(&r.phones.0);
                    let s = match sa {
                        None => r.source,
                        Some(s) if *s == r.source => *s,
                        Some(_) => Source::Mixed,
                    };
                    next.push((v, Some(s)));
                    if next.len() >= cap {
                        break 'outer;
                    }
                }
            }
            acc = next;
        }
        for (p, s) in acc {
            push(
                &mut out,
                Combo {
                    phones: p,
                    lang,
                    source: s.unwrap_or(Source::Mixed),
                },
            );
        }
    }
    if mixed && langs.len() == 2 && (2..=3).contains(&n) {
        for assign in 1..(1u32 << n) - 1 {
            let mut v = Vec::new();
            let mut en = 0;
            for (k, t) in toks.iter().enumerate() {
                let l = if assign & (1 << k) != 0 {
                    en += 1;
                    Lang::En
                } else {
                    Lang::Pl
                };
                if let Some(r) = pick(t, l).first() {
                    v.extend_from_slice(&r.phones.0);
                }
            }
            let lang = if en * 2 >= n { Lang::En } else { Lang::Pl };
            push(
                &mut out,
                Combo {
                    phones: v,
                    lang,
                    source: Source::Mixed,
                },
            );
        }
    }
    out
}

/// Per-token readings in both languages, computed with one backend call per language.
pub(crate) fn readings_for_tokens(g2p: &dyn G2p, tokens: &[&str]) -> Vec<TokReadings> {
    let pl = token_readings_batch(g2p, tokens, Lang::Pl);
    let en = token_readings_batch(g2p, tokens, Lang::En);
    pl.into_iter().zip(en).map(|(p, e)| [p, e]).collect()
}

#[derive(Debug, Clone)]
struct Hit {
    score: f32,
    exact: bool,
    span_phones: Vec<Ph>,
    span_lang: Lang,
    form_idx: u16,
    form_phones: Box<[Ph]>,
    form_lang: Lang,
}

/// In-memory phonetic index of dictionary terms.
pub struct PhoneticIndex {
    g2p: Arc<dyn G2p>,
    terms: HashMap<i64, TermEntry>,
    /// Term readings in a phoneme trie.
    store: TermStore,
    exact: HashMap<String, Vec<(i64, u16)>>,
    cache: Mutex<HashMap<String, TokReadings>>,
}

impl std::fmt::Debug for PhoneticIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhoneticIndex")
            .field("backend", &self.g2p.name())
            .field("terms", &self.terms.len())
            .finish()
    }
}

impl PhoneticIndex {
    pub fn new(g2p: Arc<dyn G2p>) -> Self {
        PhoneticIndex {
            g2p,
            terms: HashMap::new(),
            store: TermStore::default(),
            exact: HashMap::new(),
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Number of indexed terms.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Compute the readings of all words in `forms` at once. The backend may start a process per
    /// call, so do this before inserting many terms.
    pub fn prepare<'a>(&self, forms: impl IntoIterator<Item = &'a str>) {
        let words: Vec<&str> =
            forms.into_iter().flat_map(|f| tokenize(f).into_iter().map(|t| t.text)).collect();
        self.token_readings(&words);
    }

    /// Index a term. `forms` = canonical spelling + sounds-like variants; `langs` =
    /// which language readings apply (empty = both). Re-inserting replaces the term.
    pub fn insert(&mut self, term_id: i64, forms: &[String], langs: &[Lang]) {
        self.remove(term_id);
        let langs = norm_langs(langs);
        let mut entry = TermEntry {
            forms: Vec::new(),
            keys: Vec::new(),
        };
        for form in forms {
            let key = exact_key(form);
            if key.is_empty() || entry.keys.contains(&key) {
                continue;
            }
            let form_idx = entry.forms.len() as u16;
            let toks = tokenize(form);
            let texts: Vec<&str> = toks.iter().map(|t| t.text).collect();
            let tr = self.token_readings(&texts);
            let refs: Vec<&TokReadings> = tr.iter().collect();
            let mut seen: Vec<(Vec<Ph>, Lang)> = Vec::new();
            for c in combos(&refs, &langs, false, MAX_FORM_READINGS) {
                if seen.iter().any(|(p, l)| *p == c.phones && *l == c.lang) {
                    continue;
                }
                seen.push((c.phones.clone(), c.lang));
                let wlen = weighted_len(&c.phones);
                self.store.insert(term_id, form_idx, c.lang, c.phones, wlen);
            }
            self.exact
                .entry(key.clone())
                .or_default()
                .push((term_id, form_idx));
            entry.forms.push(form.clone());
            entry.keys.push(key);
        }
        self.terms.insert(term_id, entry);
    }

    /// Remove a term (no-op if absent).
    pub fn remove(&mut self, term_id: i64) {
        let Some(entry) = self.terms.remove(&term_id) else {
            return;
        };
        self.store.remove_term(term_id);
        for key in entry.keys {
            if let Some(v) = self.exact.get_mut(&key) {
                v.retain(|(t, _)| *t != term_id);
                if v.is_empty() {
                    self.exact.remove(&key);
                }
            }
        }
    }

    fn token_readings(&self, tokens: &[&str]) -> Vec<TokReadings> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let missing: Vec<&str> = {
            let mut m: Vec<&str> = tokens
                .iter()
                .copied()
                .filter(|t| !cache.contains_key(*t))
                .collect();
            m.sort_unstable();
            m.dedup();
            m
        };
        if !missing.is_empty() {
            if cache.len() + missing.len() > CACHE_LIMIT {
                cache.clear();
            }
            let fresh = readings_for_tokens(self.g2p.as_ref(), &missing);
            for (t, r) in missing.iter().zip(fresh) {
                cache.insert((*t).to_string(), r);
            }
        }
        tokens
            .iter()
            .map(|t| cache.get(*t).cloned().unwrap_or_default())
            .collect()
    }

    /// Compare one phrase reading against all term readings, calling `f` for every
    /// reading with score >= `thr`.
    fn scan(&self, phones: &[Ph], thr: f32, f: impl FnMut(&TermReading, f32)) {
        let n = phones.len();
        let wl = weighted_len(phones);
        // a skipped inflectional suffix can make the window longer than the term
        let stem_wl = weighted_len(&phones[..n.saturating_sub(MAX_SUFFIX)]);
        let params = ScanParams {
            threshold: thr,
            lo: stem_wl.min(wl) * LEN_RATIO,
            hi: wl / LEN_RATIO,
            min_phones: MIN_FUZZY_PHONES,
        };
        self.store.scan(phones, &params, f);
    }

    /// Find spans of `text` (ASR output) that sound like indexed terms.
    pub fn find(&self, text: &str, opts: &MatchOptions) -> Vec<SpanMatch> {
        self.find_with_penalty(text, opts, |_, _| 0.0)
    }

    /// Like `find`, with `penalty(term_id, words)` taken off each score. `words` is the normalized
    /// span text (see `exact_key`). Exact matches can fall below the threshold this way too.
    pub fn find_with_penalty(
        &self,
        text: &str,
        opts: &MatchOptions,
        penalty: impl Fn(i64, &str) -> f32,
    ) -> Vec<SpanMatch> {
        let toks: Vec<Token> = tokenize(text);
        if toks.is_empty() || self.terms.is_empty() {
            return Vec::new();
        }
        let texts: Vec<&str> = toks.iter().map(|t| t.text).collect();
        let tr = self.token_readings(&texts);
        let lower: Vec<String> = texts.iter().map(|t| exact_key(t)).collect();
        let both = [Lang::Pl, Lang::En];
        let thr = opts.threshold;
        let max_window = opts.max_window.max(1);

        let mut best: HashMap<(i64, usize, usize), Hit> = HashMap::new();
        for i in 0..toks.len() {
            let mut key = String::new();
            for j in i..toks.len().min(i + max_window) {
                if j > i {
                    key.push(' ');
                }
                key.push_str(&lower[j]);
                let refs: Vec<&TokReadings> = tr[i..=j].iter().collect();
                let cs = combos(&refs, &both, j - i < 2, if j - i < 2 { 6 } else { 1 });

                if let Some(ids) = self.exact.get(&key) {
                    let span = cs.first();
                    for &(tid, fidx) in ids {
                        let (fp, fl) = match self.first_reading(tid, fidx) {
                            Some(r) => (r.phones.0.into_boxed_slice(), r.lang),
                            None => (Box::default(), Lang::En),
                        };
                        best.insert(
                            (tid, i, j),
                            Hit {
                                score: 1.0,
                                exact: true,
                                span_phones: span.map(|c| c.phones.clone()).unwrap_or_default(),
                                span_lang: span.map(|c| c.lang).unwrap_or(fl),
                                form_idx: fidx,
                                form_phones: fp,
                                form_lang: fl,
                            },
                        );
                    }
                }

                for c in &cs {
                    self.scan(&c.phones, thr, |r, score| {
                        let e = best.entry((r.term_id, i, j));
                        let better = match &e {
                            std::collections::hash_map::Entry::Occupied(o) => {
                                !o.get().exact && score > o.get().score
                            }
                            std::collections::hash_map::Entry::Vacant(_) => true,
                        };
                        if better {
                            let hit = Hit {
                                score,
                                exact: false,
                                span_phones: c.phones.clone(),
                                span_lang: c.lang,
                                form_idx: r.form_idx,
                                form_phones: r.phones.clone(),
                                form_lang: r.lang,
                            };
                            match e {
                                std::collections::hash_map::Entry::Occupied(mut o) => {
                                    *o.get_mut() = hit
                                }
                                std::collections::hash_map::Entry::Vacant(v) => {
                                    v.insert(hit);
                                }
                            }
                        }
                    });
                }
            }
        }

        // Non-max suppression per term: best span wins, overlapping spans dropped.
        let mut per_term: HashMap<i64, Vec<(usize, usize, Hit)>> = HashMap::new();
        for ((tid, i, j), h) in best {
            per_term.entry(tid).or_default().push((i, j, h));
        }
        let mut spans: HashMap<(usize, usize), Vec<Candidate>> = HashMap::new();
        for (tid, mut hits) in per_term {
            hits.sort_by(|a, b| {
                b.2.exact
                    .cmp(&a.2.exact)
                    .then(
                        b.2.score
                            .partial_cmp(&a.2.score)
                            .unwrap_or(std::cmp::Ordering::Equal),
                    )
                    .then((b.1 - b.0).cmp(&(a.1 - a.0)))
                    .then(a.0.cmp(&b.0))
            });
            let mut taken: Vec<(usize, usize)> = Vec::new();
            for (i, j, h) in hits {
                if taken.iter().any(|&(a, b)| i <= b && a <= j) {
                    continue;
                }
                taken.push((i, j));
                // A span dropped here stays taken, so that "work with" does not replace "work".
                let p = penalty(tid, &lower[i..=j].join(" "));
                let score = h.score - p;
                if p > 0.0 && score < thr {
                    continue;
                }
                let entry = &self.terms[&tid];
                spans.entry((i, j)).or_default().push(Candidate {
                    term_id: tid,
                    score,
                    matched_form: entry.forms[h.form_idx as usize].clone(),
                    span_ipa: Phones(h.span_phones).to_string(),
                    form_ipa: Phones(h.form_phones.to_vec()).to_string(),
                    span_lang: h.span_lang,
                    form_lang: h.form_lang,
                    exact: h.exact,
                });
            }
        }

        let mut out: Vec<SpanMatch> = spans
            .into_iter()
            .map(|((i, j), mut cands)| {
                cands.sort_by(|a, b| {
                    b.exact.cmp(&a.exact).then(
                        b.score
                            .partial_cmp(&a.score)
                            .unwrap_or(std::cmp::Ordering::Equal),
                    )
                });
                cands.truncate(opts.max_candidates_per_span.max(1));
                let (s, e) = (toks[i].start, toks[j].end);
                SpanMatch {
                    byte_start: s,
                    byte_end: e,
                    text: text[s..e].to_string(),
                    candidates: cands,
                }
            })
            .collect();
        let top = |s: &SpanMatch| s.candidates.first().map(|c| c.score).unwrap_or(0.0);
        out.sort_by(|a, b| {
            top(b)
                .partial_cmp(&top(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out.truncate(opts.max_spans);
        out.sort_by_key(|s| (s.byte_start, s.byte_end));
        out
    }

    fn first_reading(&self, term_id: i64, form_idx: u16) -> Option<Reading> {
        self.store
            .iter()
            .find(|r| r.term_id == term_id && r.form_idx == form_idx)
            .map(|r| Reading {
                phones: Phones(r.phones.to_vec()),
                lang: r.lang,
                source: Source::Mixed,
            })
    }

    /// Free-form sounds-like lookup of `query` against all terms. Best score per term,
    /// sorted descending (scores below 0.3 are dropped).
    pub fn search(&self, query: &str, limit: usize) -> Vec<SearchHit> {
        let toks = tokenize(query);
        if toks.is_empty() {
            return Vec::new();
        }
        let texts: Vec<&str> = toks.iter().map(|t| t.text).collect();
        let tr = self.token_readings(&texts);
        let refs: Vec<&TokReadings> = tr.iter().collect();
        let mut best: HashMap<i64, (f32, u16)> = HashMap::new();
        if let Some(ids) = self.exact.get(&exact_key(query)) {
            for &(tid, fidx) in ids {
                best.insert(tid, (1.0, fidx));
            }
        }
        for c in combos(&refs, &[Lang::Pl, Lang::En], true, 16) {
            self.scan(&c.phones, 0.3, |r, score| {
                let e = best.entry(r.term_id).or_insert((0.0, r.form_idx));
                if score > e.0 {
                    *e = (score, r.form_idx);
                }
            });
        }
        let mut hits: Vec<SearchHit> = best
            .into_iter()
            .map(|(tid, (score, fidx))| SearchHit {
                term_id: tid,
                score,
                matched_form: self.terms[&tid].forms[fidx as usize].clone(),
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.term_id.cmp(&b.term_id))
        });
        hits.truncate(limit);
        hits
    }
}

/// Phrase readings (words concatenated) in the given languages (empty = both).
pub fn phrase_readings(g2p: &dyn G2p, text: &str, langs: &[Lang]) -> Vec<Reading> {
    let toks = tokenize(text);
    let texts: Vec<&str> = toks.iter().map(|t| t.text).collect();
    let tr = readings_for_tokens(g2p, &texts);
    let refs: Vec<&TokReadings> = tr.iter().collect();
    combos(&refs, &norm_langs(langs), false, 16)
        .into_iter()
        .map(|c| Reading {
            phones: Phones(c.phones),
            lang: c.lang,
            source: c.source,
        })
        .collect()
}

/// Best matching window of `query` inside `text`: (score, byte range).
pub fn best_window_match(
    g2p: &dyn G2p,
    query: &str,
    text: &str,
) -> Option<(f32, std::ops::Range<usize>)> {
    let qt = tokenize(query);
    let tt = tokenize(text);
    if qt.is_empty() || tt.is_empty() {
        return None;
    }
    let qtexts: Vec<&str> = qt.iter().map(|t| t.text).collect();
    let qr = readings_for_tokens(g2p, &qtexts);
    let qrefs: Vec<&TokReadings> = qr.iter().collect();
    let qcombos: Vec<(Vec<Ph>, f32)> = combos(&qrefs, &[Lang::Pl, Lang::En], true, 16)
        .into_iter()
        .map(|c| {
            let w = weighted_len(&c.phones);
            (c.phones, w)
        })
        .collect();
    let qkey = exact_key(query);
    let ttexts: Vec<&str> = tt.iter().map(|t| t.text).collect();
    let tr = readings_for_tokens(g2p, &ttexts);
    let max_w = (qt.len() + 2).clamp(4, 8);
    let mut best: Option<(f32, std::ops::Range<usize>)> = None;
    for i in 0..tt.len() {
        for j in i..tt.len().min(i + max_w) {
            let range = tt[i].start..tt[j].end;
            if exact_key(&text[range.clone()]) == qkey {
                return Some((1.0, range));
            }
            let refs: Vec<&TokReadings> = tr[i..=j].iter().collect();
            for c in combos(&refs, &[Lang::Pl, Lang::En], true, 16) {
                let wl = weighted_len(&c.phones);
                for (qp, qw) in &qcombos {
                    let d = distance_bounded(&c.phones, qp, f32::MAX).unwrap_or(f32::MAX);
                    let s = score_from(d, wl, *qw);
                    if best.as_ref().is_none_or(|(b, _)| s > *b) {
                        best = Some((s, range.clone()));
                    }
                }
            }
        }
    }
    best
}
