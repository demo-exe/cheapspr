//! Cross-lingual (Polish + English) phonetic matching for a dictation app.
//!
//! Finds spans of ASR output that *sound like* user-dictionary terms, across
//! languages: "wu pe en" → VPN, "Thomas" → Tomasz, "dżejson" → JSON.
//!
//! Pipeline: tokenizer → per-token G2P readings in both languages (Polish rules,
//! CMUdict / LTS / espeak-ng for English, letter/digit spelling for acronyms) →
//! windows of 1..=4 tokens → weighted phoneme edit distance against every term
//! reading (with length / coarse-class prefilters) → per-term non-max suppression.

pub mod distance;
pub mod english;
pub mod espeak;
pub mod g2p;
pub mod index;
pub mod inventory;
pub mod polish;
pub mod spell;
pub mod tokenize;
mod trie;

pub use distance::{distance, similarity, weighted_len};
pub use espeak::{parse_ipa, EspeakG2p};
pub use g2p::{default_g2p, G2p, LayeredG2p, Reading, RulesG2p, Source};
pub use index::{
    best_window_match, phrase_readings, Candidate, MatchOptions, PhoneticIndex, SearchHit,
    SpanMatch, DEFAULT_THRESHOLD,
};
pub use inventory::{coarse_key, Ph, Phones};

/// Language of a reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    Pl,
    En,
}

#[cfg(test)]
mod tests;
