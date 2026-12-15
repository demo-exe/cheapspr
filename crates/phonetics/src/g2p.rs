//! The `G2p` trait and the pure-Rust / layered backends.

use crate::english::{cmudict_lookup, english_lts};
use crate::espeak::EspeakG2p;
use crate::inventory::Phones;
use crate::polish::polish_phones;
use crate::Lang;
use std::sync::Arc;

/// Where a reading came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// Polish orthographic rules.
    Rules,
    /// CMU pronouncing dictionary.
    Cmudict,
    /// English letter-to-sound fallback rules.
    Lts,
    /// espeak-ng.
    Espeak,
    /// Letter-by-letter / digit spelling (or a mix of spelling and words).
    Spelled,
    /// Phrase built from readings of different sources.
    Mixed,
}

/// One pronunciation of a word or phrase in one language.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Reading {
    pub phones: Phones,
    pub lang: Lang,
    pub source: Source,
}

/// Grapheme-to-phoneme backend. Handles single orthographic words; acronym and digit
/// spelling is layered on top by the crate (see [`crate::spell`]).
pub trait G2p: Send + Sync {
    /// Backend identifier (shown in debug output).
    fn name(&self) -> String;

    /// All readings of a single word in `lang` (possibly empty).
    fn word(&self, word: &str, lang: Lang) -> Vec<Reading>;

    /// Batched variant; backends with per-call overhead (espeak) override this.
    fn words(&self, words: &[&str], lang: Lang) -> Vec<Vec<Reading>> {
        words.iter().map(|w| self.word(w, lang)).collect()
    }
}

/// Pure-Rust backend: Polish rules, CMUdict + LTS fallback for English.
#[derive(Debug, Clone, Default)]
pub struct RulesG2p;

impl RulesG2p {
    pub fn new() -> Self {
        RulesG2p
    }
}

pub(crate) fn polish_reading(word: &str) -> Vec<Reading> {
    let p = polish_phones(word);
    if p.is_empty() {
        return Vec::new();
    }
    vec![Reading {
        phones: Phones(p),
        lang: Lang::Pl,
        source: Source::Rules,
    }]
}

pub(crate) fn cmudict_readings(word: &str) -> Option<Vec<Reading>> {
    cmudict_lookup(word).map(|v| {
        let mut out: Vec<Reading> = Vec::new();
        for p in v {
            let r = Reading {
                phones: Phones(p),
                lang: Lang::En,
                source: Source::Cmudict,
            };
            if !out.contains(&r) {
                out.push(r);
            }
        }
        out
    })
}

fn lts_reading(word: &str) -> Vec<Reading> {
    let p = english_lts(word);
    if p.is_empty() {
        return Vec::new();
    }
    vec![Reading {
        phones: Phones(p),
        lang: Lang::En,
        source: Source::Lts,
    }]
}

impl G2p for RulesG2p {
    fn name(&self) -> String {
        "rules-v1".into()
    }

    fn word(&self, word: &str, lang: Lang) -> Vec<Reading> {
        match lang {
            Lang::Pl => polish_reading(word),
            Lang::En => cmudict_readings(word).unwrap_or_else(|| lts_reading(word)),
        }
    }
}

/// Layered backend: CMUdict for known English words, espeak for OOV English words,
/// Polish rules (+ espeak-pl as an extra reading) for Polish.
#[derive(Debug, Clone)]
pub struct LayeredG2p {
    espeak: EspeakG2p,
}

impl LayeredG2p {
    pub fn new(espeak: EspeakG2p) -> Self {
        LayeredG2p { espeak }
    }
}

impl G2p for LayeredG2p {
    fn name(&self) -> String {
        "layered-cmudict-espeak-v1".into()
    }

    fn word(&self, word: &str, lang: Lang) -> Vec<Reading> {
        self.words(&[word], lang).pop().unwrap_or_default()
    }

    fn words(&self, words: &[&str], lang: Lang) -> Vec<Vec<Reading>> {
        match lang {
            Lang::Pl => {
                let mut base: Vec<Vec<Reading>> = words.iter().map(|w| polish_reading(w)).collect();
                let extra = self.espeak.words(words, Lang::Pl);
                for (b, e) in base.iter_mut().zip(extra) {
                    for r in e {
                        if !b.iter().any(|x| x.phones == r.phones) {
                            b.push(r);
                        }
                    }
                }
                base
            }
            Lang::En => {
                let mut out: Vec<Vec<Reading>> = Vec::with_capacity(words.len());
                let mut oov_idx = Vec::new();
                let mut oov = Vec::new();
                for (i, w) in words.iter().enumerate() {
                    match cmudict_readings(w) {
                        Some(r) => out.push(r),
                        None => {
                            out.push(Vec::new());
                            oov_idx.push(i);
                            oov.push(*w);
                        }
                    }
                }
                if !oov.is_empty() {
                    let es = self.espeak.words(&oov, Lang::En);
                    for (k, i) in oov_idx.into_iter().enumerate() {
                        let r = es.get(k).cloned().unwrap_or_default();
                        out[i] = if r.is_empty() { lts_reading(words[i]) } else { r };
                    }
                }
                out
            }
        }
    }
}

/// Default backend: layered CMUdict + espeak-ng when `espeak-ng` is installed,
/// otherwise the pure-Rust rules.
pub fn default_g2p() -> Arc<dyn G2p> {
    match EspeakG2p::detect() {
        Some(e) => Arc::new(LayeredG2p::new(e)),
        None => Arc::new(RulesG2p::new()),
    }
}
