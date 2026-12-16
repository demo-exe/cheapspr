//! Learning from outcomes: which (heard words → dictionary term) suggestions turn out right.
//!
//! Every suggestion shown to the correction stage gets a verdict from the final text. Rejections
//! lower the match score of that pair only, until it falls below the threshold.

use std::collections::HashMap;

use cheapspr_phonetics::tokenize::{exact_key, tokenize};

use crate::db::Dictation;
use crate::dict::AnnotatedSpan;

/// Match score lost per point of negative balance.
const PENALTY_STEP: f32 = 0.03;
/// Higher than a rejection, so that a suggestion that is right one time in four stays available.
const ACCEPT_POINTS: i64 = 3;
const FIXUP_POINTS: i64 = 5;
const BALANCE_MIN: i64 = -10;
const BALANCE_MAX: i64 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vote {
    Accept,
    Reject,
    /// The user's spoken comment led to this term.
    FixupAccept,
    FixupReject,
}

impl Vote {
    pub fn accepts(self) -> bool {
        matches!(self, Vote::Accept | Vote::FixupAccept)
    }

    /// New balance (positive = rejected more than accepted).
    pub fn apply(self, balance: i64) -> i64 {
        let b = match self {
            Vote::Accept => balance - ACCEPT_POINTS,
            Vote::Reject => balance + 1,
            Vote::FixupAccept => balance.min(0) - FIXUP_POINTS,
            Vote::FixupReject => balance.max(0) + FIXUP_POINTS,
        };
        b.clamp(BALANCE_MIN, BALANCE_MAX)
    }
}

pub fn penalty(balance: i64) -> f32 {
    balance.max(0) as f32 * PENALTY_STEP
}

/// A suggestion: normalized heard words and the term offered for them.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Pair {
    pub term_id: i64,
    pub heard: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PairStat {
    pub term_id: i64,
    pub canonical: String,
    pub heard: String,
    pub accepted: i64,
    pub rejected: i64,
    pub balance: i64,
}

/// Whether the text at a span ended up as the term. None = the words were dropped, which says nothing.
/// `heard` is normalized, `canonical` and `replaced_by` are in their original spelling.
fn verdict(heard: &str, canonical: &str, replaced_by: &[&str]) -> Option<bool> {
    if replaced_by.is_empty() {
        return None;
    }
    let squash = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let (term, heard) = (squash(canonical), squash(heard));
    let n = replaced_by.len();
    // All runs of words, joined: the term may be written with or without spaces.
    let runs: Vec<String> = (0..n)
        .flat_map(|i| (i + 1..=n.min(i + 6)).map(move |j| (i, j)))
        .map(|(i, j)| squash(&replaced_by[i..j].concat()))
        .collect();
    if runs.iter().any(|r| r.to_lowercase() == term.to_lowercase()) {
        return Some(true);
    }
    // Inflected forms: "Grafanę", "Tomaszem", "VPN-a".
    let len = term.chars().count();
    let stem = if len >= 4 { term.trim_end_matches(['a', 'e', 'i', 'o', 'u', 'y']) } else { &term };
    let inflected = |r: &str| !stem.is_empty() && r.starts_with(stem) && r.chars().count() <= len + 3;
    if let Some(kept) = runs.iter().find(|r| r.to_lowercase() == heard) {
        // Already right apart from its case, or an ordinary word ("lokal" for Loki).
        return Some(inflected(kept));
    }
    Some(runs.iter().any(|r| inflected(r)))
}

/// For each word of `a`, the index of the same word in `b` (longest common subsequence).
fn align(a: &[String], b: &[String]) -> Vec<Option<usize>> {
    let w = b.len() + 1;
    let mut lcs = vec![0u32; (a.len() + 1) * w];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i * w + j] =
                if a[i] == b[j] { lcs[(i + 1) * w + j + 1] + 1 } else { lcs[(i + 1) * w + j].max(lcs[i * w + j + 1]) };
        }
    }
    let mut out = vec![None; a.len()];
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out[i] = Some(j);
            i += 1;
            j += 1;
        } else if lcs[(i + 1) * w + j] >= lcs[i * w + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Verdict for every suggestion in `spans`, at most one per pair: accepted if it was right anywhere.
fn verdicts(raw: &str, spans: &[AnnotatedSpan], fin: &str) -> HashMap<Pair, bool> {
    let toks = tokenize(raw);
    let words = |t: &str| tokenize(t).iter().map(|x| exact_key(x.text)).collect::<Vec<_>>();
    let b = words(fin);
    let written: Vec<&str> = tokenize(fin).iter().map(|t| t.text).collect();
    let map = align(&words(raw), &b);
    let mut out: HashMap<Pair, bool> = HashMap::new();
    for s in spans {
        let Some(first) = toks.iter().position(|t| t.start >= s.byte_start) else { continue };
        let after = toks.iter().position(|t| t.start >= s.byte_end).unwrap_or(toks.len());
        let from = map[..first].iter().rev().flatten().next().map_or(0, |j| j + 1);
        let to = map[after..].iter().flatten().next().copied().unwrap_or(b.len());
        let replaced_by = &written[from..to.max(from)];
        let heard = exact_key(&s.text);
        for c in &s.candidates {
            if c.force || heard == exact_key(&c.canonical) {
                continue;
            }
            if let Some(v) = verdict(&heard, &c.canonical, replaced_by) {
                *out.entry(Pair { term_id: c.term_id, heard: heard.clone() }).or_default() |= v;
            }
        }
    }
    out
}

/// Votes from one corrected dictation.
pub fn correction_votes(raw: &str, spans: &[AnnotatedSpan], fin: &str) -> Vec<(Pair, Vote)> {
    verdicts(raw, spans, fin).into_iter().map(|(p, ok)| (p, if ok { Vote::Accept } else { Vote::Reject })).collect()
}

/// Votes from a fixup: only the suggestions whose outcome it changed.
pub fn fixup_votes(raw: &str, spans: &[AnnotatedSpan], before: &str, after: &str) -> Vec<(Pair, Vote)> {
    let old = verdicts(raw, spans, before);
    verdicts(raw, spans, after)
        .into_iter()
        .filter(|(p, ok)| old.get(p) != Some(ok))
        // A rejection is news only when the term had been written there.
        .filter(|(p, ok)| *ok || old.contains_key(p))
        .map(|(p, ok)| (p, if ok { Vote::FixupAccept } else { Vote::FixupReject }))
        .collect()
}

/// Dictations typed into the CLI are mostly tests.
pub fn learns_from(kind: &str) -> bool {
    matches!(kind, "dictate" | "api")
}

/// Votes that stored history implies, oldest first. `history` must be ordered by id.
pub fn replay(history: &[Dictation]) -> Vec<(Pair, Vote)> {
    let by_id: HashMap<i64, &Dictation> = history.iter().map(|d| (d.id, d)).collect();
    let mut out = Vec::new();
    for d in history {
        let Ok(spans) = serde_json::from_value::<Vec<AnnotatedSpan>>(d.annotations.clone()) else { continue };
        if d.kind == "fixup" {
            if let Some(p) = d.parent_id.and_then(|id| by_id.get(&id)) {
                out.extend(fixup_votes(&d.raw_text, &spans, &p.final_text, &d.final_text));
            }
        } else if learns_from(&d.kind) {
            // The final text differs from the model's when its answer was discarded.
            let used = d.llm_text.as_ref().is_some_and(|t| {
                let (t, f) = (t.trim(), d.final_text.trim());
                t == f || (!f.is_empty() && t.starts_with(f))
            });
            if used {
                out.extend(correction_votes(&d.raw_text, &spans, &d.final_text));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::AnnotatedCandidate;

    fn span(raw: &str, text: &str, canonical: &str) -> AnnotatedSpan {
        let start = raw.find(text).unwrap();
        AnnotatedSpan {
            byte_start: start,
            byte_end: start + text.len(),
            text: text.into(),
            candidates: vec![AnnotatedCandidate {
                term_id: 1,
                canonical: canonical.into(),
                context: String::new(),
                score: 0.87,
                matched_form: canonical.into(),
                span_ipa: String::new(),
                form_ipa: String::new(),
                exact: false,
                force: false,
            }],
        }
    }

    fn vote(raw: &str, heard: &str, canonical: &str, fin: &str) -> Option<bool> {
        let v = correction_votes(raw, &[span(raw, heard, canonical)], fin);
        v.first().map(|(_, v)| v.accepts())
    }

    #[test]
    fn judges_by_position() {
        assert_eq!(vote("how does that work in Orca", "work", "Orca", "How does that work in Orca?"), Some(false));
        assert_eq!(vote("open ork and check", "ork", "Orca", "Open Orca and check."), Some(true));
        assert_eq!(vote("open a new work tree", "work tree", "worktree", "Open a new worktree."), Some(true));
        assert_eq!(vote("open a new work tree", "work", "Orca", "Open a new worktree."), Some(false));
        assert_eq!(vote("all work trees here", "work trees", "worktree", "All worktrees here."), Some(true));
        assert_eq!(vote("sprawdź grafanę proszę", "grafanę", "Grafana", "Sprawdź Grafanę, proszę."), Some(true));
        assert_eq!(vote("to jest lokal", "lokal", "Loki", "To jest lokal."), Some(false));
        assert_eq!(vote("sprawdź gra fanę proszę", "gra fanę", "Grafana", "Sprawdź Grafanę, proszę."), Some(true));
        assert_eq!(vote("w wu pe enie działa", "wu pe enie", "VPN", "W VPN-ie działa."), Some(true));
        assert_eq!(vote("uh work work now", "uh", "Orca", "Work now."), None);
    }

    #[test]
    fn verbatim_and_forced_terms_are_not_scored() {
        assert_eq!(vote("open orca", "orca", "Orca", "Open Orca."), None);
        let mut s = span("open ork", "ork", "Orca");
        s.candidates[0].force = true;
        assert!(correction_votes("open ork", &[s], "Open Orca.").is_empty());
    }

    #[test]
    fn one_vote_per_pair_and_dictation() {
        let raw = "work here and work there";
        let (a, mut b) = (span(raw, "work", "Orca"), span(raw, "work", "Orca"));
        (b.byte_start, b.byte_end) = (14, 18);
        let v = correction_votes(raw, &[a.clone(), b.clone()], "Work here and work there.");
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), [Vote::Reject]);
        let v = correction_votes(raw, &[a, b], "Work here and Orca there.");
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), [Vote::Accept]);
    }

    #[test]
    fn fixup_votes_only_on_changes() {
        let raw = "start on your work today";
        let s = [span(raw, "work", "Orca")];
        let votes = |before, after| fixup_votes(raw, &s, before, after).into_iter().map(|x| x.1).collect::<Vec<_>>();
        assert_eq!(votes("Start on your Orca today.", "Start on your work today."), [Vote::FixupReject]);
        assert_eq!(votes("Start on your work today.", "Start on your Orca today."), [Vote::FixupAccept]);
        assert!(votes("Start on your work today.", "Start on your work tomorrow.").is_empty());
    }

    #[test]
    fn balance_moves() {
        let after = |votes: &[Vote]| votes.iter().fold(0, |b, v| v.apply(b));
        assert!(0.87 - penalty(after(&[Vote::Reject; 5])) > 0.71);
        assert!(0.87 - penalty(after(&[Vote::Reject; 6])) < 0.72);
        assert_eq!(after(&[Vote::Reject, Vote::Reject, Vote::Reject, Vote::Accept]), 0);
        assert_eq!(penalty(after(&[[Vote::Reject; 20].as_slice(), &[Vote::FixupAccept]].concat())), 0.0);
        assert_eq!(penalty(after(&[Vote::Accept])), 0.0);
    }
}
