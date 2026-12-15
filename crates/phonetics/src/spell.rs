//! Acronym / letter / digit spelling and per-token reading assembly.
//!
//! A token is turned into one or more *plans* (sequences of parts). Each part is
//! either an orthographic word (sent to the G2P backend), a run of letters spelled
//! letter-by-letter, or a run of digits spelled digit-by-digit. Plans are rendered in
//! each language separately, so "VPN" gets /vipiɛn/ (EN) and /fawpɛɛn/ (PL).

use crate::english::arpabet_str;
use crate::g2p::{G2p, Reading, Source};
use crate::inventory::{Ph, Phones};
use crate::polish::polish_phones;
use crate::Lang;
use std::collections::HashMap;

/// Max readings kept per token per language.
pub const MAX_TOKEN_READINGS: usize = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Part {
    Word(String),
    Letters(String),
    Digits(String),
}

/// English letter name (ARPAbet).
fn en_letter(c: char) -> &'static str {
    match c {
        'a' => "EY",
        'b' => "B IY",
        'c' => "S IY",
        'd' => "D IY",
        'e' => "IY",
        'f' => "EH F",
        'g' => "JH IY",
        'h' => "EY CH",
        'i' => "AY",
        'j' => "JH EY",
        'k' => "K EY",
        'l' => "EH L",
        'm' => "EH M",
        'n' => "EH N",
        'o' => "OW",
        'p' => "P IY",
        'q' => "K Y UW",
        'r' => "AA R",
        's' => "EH S",
        't' => "T IY",
        'u' => "Y UW",
        'v' => "V IY",
        'w' => "D AH B AH0 L Y UW",
        'x' => "EH K S",
        'y' => "W AY",
        'z' => "Z IY",
        _ => "",
    }
}

/// Polish letter name (orthographic, rendered by the Polish rules).
fn pl_letter(c: char) -> &'static str {
    match c {
        'a' => "a",
        'ą' => "ą",
        'b' => "be",
        'c' => "ce",
        'ć' => "cie",
        'd' => "de",
        'e' => "e",
        'ę' => "ę",
        'f' => "ef",
        'g' => "gie",
        'h' => "ha",
        'i' => "i",
        'j' => "jot",
        'k' => "ka",
        'l' => "el",
        'ł' => "eł",
        'm' => "em",
        'n' => "en",
        'ń' => "eń",
        'o' => "o",
        'ó' => "u",
        'p' => "pe",
        'q' => "ku",
        'r' => "er",
        's' => "es",
        'ś' => "eś",
        't' => "te",
        'u' => "u",
        'v' => "fał",
        'w' => "wu",
        'x' => "iks",
        'y' => "igrek",
        'z' => "zet",
        'ź' => "ziet",
        'ż' => "żet",
        _ => "",
    }
}

fn en_digit(d: char) -> &'static str {
    match d {
        '0' => "Z IH R OW",
        '1' => "W AH N",
        '2' => "T UW",
        '3' => "TH R IY",
        '4' => "F AO R",
        '5' => "F AY V",
        '6' => "S IH K S",
        '7' => "S EH V AH0 N",
        '8' => "EY T",
        '9' => "N AY N",
        _ => "",
    }
}

fn pl_digit(d: char) -> &'static str {
    match d {
        '0' => "zero",
        '1' => "jeden",
        '2' => "dwa",
        '3' => "trzy",
        '4' => "cztery",
        '5' => "pięć",
        '6' => "sześć",
        '7' => "siedem",
        '8' => "osiem",
        '9' => "dziewięć",
        _ => "",
    }
}

/// Spell letters one by one in `lang`.
pub fn spell_letters(letters: &str, lang: Lang) -> Vec<Ph> {
    let mut out = Vec::new();
    for c in letters.chars().flat_map(|c| c.to_lowercase()) {
        match lang {
            Lang::En => out.extend(arpabet_str(en_letter(c))),
            Lang::Pl => out.extend(polish_phones(pl_letter(c))),
        }
    }
    out
}

/// Spell digits one by one in `lang`.
pub fn spell_digits(digits: &str, lang: Lang) -> Vec<Ph> {
    let mut out = Vec::new();
    for d in digits.chars() {
        match lang {
            Lang::En => out.extend(arpabet_str(en_digit(d))),
            Lang::Pl => out.extend(polish_phones(pl_digit(d))),
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SegKind {
    Upper,
    Lower,
    Digit,
}

/// Split at letter/digit boundaries and case changes ("PostgreSQL" → Postgre|SQL,
/// "SQLServer" → SQL|Server, "k8s" → k|8|s).
fn segments(token: &str) -> Vec<(String, SegKind)> {
    let chars: Vec<char> = token.chars().filter(|c| c.is_alphanumeric()).collect();
    let kind = |c: char| {
        if c.is_numeric() {
            SegKind::Digit
        } else if c.is_uppercase() {
            SegKind::Upper
        } else {
            SegKind::Lower
        }
    };
    let mut segs: Vec<(String, SegKind)> = Vec::new();
    let mut cur = String::new();
    let mut cur_kind: Option<SegKind> = None;
    for (i, &c) in chars.iter().enumerate() {
        let k = kind(c);
        let split = match (cur_kind, k) {
            (None, _) => false,
            (Some(SegKind::Digit), SegKind::Digit) => false,
            (Some(SegKind::Digit), _) | (Some(_), SegKind::Digit) => true,
            (Some(SegKind::Lower), SegKind::Upper) => true,
            // "SQLServer": upper run followed by Upper+lower → split before that Upper
            (Some(SegKind::Upper), SegKind::Upper) => {
                chars.get(i + 1).is_some_and(|n| n.is_lowercase()) && cur.chars().count() >= 2
            }
            _ => false,
        };
        if split {
            segs.push((std::mem::take(&mut cur), cur_kind.unwrap()));
        }
        // Title-case segment ("Server") is classified as lower once a lowercase follows
        cur_kind = match (cur_kind, k, split) {
            (Some(SegKind::Upper), SegKind::Lower, false) if cur.chars().count() == 1 => {
                Some(SegKind::Lower)
            }
            (Some(prev), _, false) => Some(prev),
            _ => Some(k),
        };
        cur.push(c);
    }
    if let Some(k) = cur_kind {
        if !cur.is_empty() {
            segs.push((cur, k));
        }
    }
    segs
}

fn has_vowel(s: &str) -> bool {
    s.chars()
        .flat_map(|c| c.to_lowercase())
        .any(|c| "aeiouyąęó".contains(c))
}

const PL_LETTER_WORDS: &[&str] = &["a", "i", "o", "u", "w", "z"];
const EN_LETTER_WORDS: &[&str] = &["a", "i"];

/// Build pronunciation plans for one token. The first plan is the preferred one.
pub(crate) fn plans(token: &str, lang: Lang) -> Vec<Vec<Part>> {
    let segs = segments(token);
    let letters_only = segs.iter().all(|(_, k)| *k != SegKind::Digit);
    let n_chars = token.chars().filter(|c| c.is_alphanumeric()).count();
    let mut out: Vec<Vec<Part>> = Vec::new();
    if segs.is_empty() {
        return out;
    }
    if segs.len() == 1 {
        let (s, k) = &segs[0];
        match k {
            SegKind::Digit => out.push(vec![Part::Digits(s.clone())]),
            _ if n_chars == 1 => {
                let lw = s.to_lowercase();
                let is_word = match lang {
                    Lang::Pl => PL_LETTER_WORDS.contains(&lw.as_str()),
                    Lang::En => EN_LETTER_WORDS.contains(&lw.as_str()),
                };
                if is_word {
                    out.push(vec![Part::Word(s.clone())]);
                    out.push(vec![Part::Letters(s.clone())]);
                } else {
                    out.push(vec![Part::Letters(s.clone())]);
                }
            }
            SegKind::Upper if (2..=6).contains(&n_chars) => {
                out.push(vec![Part::Letters(s.clone())]);
                // read as a word (NATO) only when pronounceable
                if has_vowel(s) {
                    out.push(vec![Part::Word(s.clone())]);
                }
                let mut it = s.chars();
                let first: String = it.next().into_iter().collect();
                let rest: String = it.collect();
                if rest.chars().count() >= 2 && has_vowel(&rest) {
                    out.push(vec![Part::Letters(first), Part::Word(rest)]);
                }
            }
            _ => out.push(vec![Part::Word(s.clone())]),
        }
        return out;
    }
    if letters_only {
        out.push(vec![Part::Word(token.to_string())]);
    }
    let spelled: Vec<Part> = segs
        .iter()
        .map(|(s, k)| match k {
            SegKind::Digit => Part::Digits(s.clone()),
            _ if s.chars().count() == 1 => Part::Letters(s.clone()),
            SegKind::Upper if s.chars().count() <= 6 => Part::Letters(s.clone()),
            _ => Part::Word(s.clone()),
        })
        .collect();
    let words: Vec<Part> = segs
        .iter()
        .map(|(s, k)| match k {
            SegKind::Digit => Part::Digits(s.clone()),
            _ if !has_vowel(s) => Part::Letters(s.clone()),
            _ => Part::Word(s.clone()),
        })
        .collect();
    for p in [spelled, words] {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Readings for many tokens in one language, calling the backend once for all words.
pub fn token_readings_batch(g2p: &dyn G2p, tokens: &[&str], lang: Lang) -> Vec<Vec<Reading>> {
    let all_plans: Vec<Vec<Vec<Part>>> = tokens.iter().map(|t| plans(t, lang)).collect();
    // collect unique words
    let mut words: Vec<String> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for plan in all_plans.iter().flatten() {
        for part in plan {
            if let Part::Word(w) = part {
                if !index.contains_key(w) {
                    index.insert(w.clone(), words.len());
                    words.push(w.clone());
                }
            }
        }
    }
    let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
    let word_readings = if refs.is_empty() {
        Vec::new()
    } else {
        g2p.words(&refs, lang)
    };

    all_plans
        .iter()
        .map(|token_plans| {
            let mut out: Vec<Reading> = Vec::new();
            for plan in token_plans {
                // cartesian product of part alternatives
                let mut acc: Vec<(Vec<Ph>, Option<Source>)> = vec![(Vec::new(), None)];
                for part in plan {
                    let alts: Vec<(Vec<Ph>, Source)> = match part {
                        Part::Word(w) => word_readings
                            .get(index[w])
                            .map(|v| {
                                v.iter()
                                    .map(|r| (r.phones.0.clone(), r.source))
                                    .collect()
                            })
                            .unwrap_or_default(),
                        Part::Letters(l) => vec![(spell_letters(l, lang), Source::Spelled)],
                        Part::Digits(d) => vec![(spell_digits(d, lang), Source::Spelled)],
                    };
                    if alts.is_empty() {
                        acc.clear();
                        break;
                    }
                    let mut next = Vec::new();
                    for (a, src_a) in &acc {
                        for (b, src_b) in alts.iter().take(3) {
                            let mut v = a.clone();
                            v.extend_from_slice(b);
                            let src = match src_a {
                                None => *src_b,
                                Some(s) if s == src_b => *s,
                                Some(_) => Source::Spelled,
                            };
                            next.push((v, Some(src)));
                            if next.len() >= 4 {
                                break;
                            }
                        }
                    }
                    acc = next;
                }
                let multi = plan.len() > 1;
                for (p, src) in acc {
                    if p.is_empty() || out.iter().any(|r| r.phones.0 == p) {
                        continue;
                    }
                    let source = if multi {
                        Source::Spelled
                    } else {
                        src.unwrap_or(Source::Spelled)
                    };
                    out.push(Reading {
                        phones: Phones(p),
                        lang,
                        source,
                    });
                }
            }
            out.truncate(MAX_TOKEN_READINGS);
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g2p::RulesG2p;

    fn ipas(token: &str, lang: Lang) -> Vec<String> {
        token_readings_batch(&RulesG2p, &[token], lang)[0]
            .iter()
            .map(|r| r.phones.to_string())
            .collect()
    }

    #[test]
    fn acronym_spelling_both_languages() {
        let en = ipas("VPN", Lang::En);
        assert_eq!(en[0], "vipiɛn");
        let pl = ipas("VPN", Lang::Pl);
        assert_eq!(pl[0], "fawpɛɛn");
        // JSON: spelled, read as a word, and "J" + "son"
        let en = ipas("JSON", Lang::En);
        assert!(en.contains(&"dʒɛjɛsɔwɛn".to_string()), "{en:?}");
        assert!(en.iter().any(|s| s.starts_with("dʒɛjs")), "{en:?}");
        let pl = ipas("JSON", Lang::Pl);
        assert_eq!(pl[0], "jɔtɛsɔɛn");
    }

    #[test]
    fn digits_and_mixed() {
        assert_eq!(ipas("2", Lang::En), ["tu"]);
        assert_eq!(ipas("2", Lang::Pl), ["dva"]);
        let k8s = ipas("k8s", Lang::En);
        assert_eq!(k8s[0], "kɛjɛjtɛs");
        let pg = ipas("PostgreSQL", Lang::Pl);
        assert!(pg.iter().any(|s| s.ends_with("ɛskuɛl")), "{pg:?}");
    }

    #[test]
    fn segmentation() {
        let s: Vec<String> = segments("SQLServer").into_iter().map(|x| x.0).collect();
        assert_eq!(s, ["SQL", "Server"]);
        let s: Vec<String> = segments("PostgreSQL").into_iter().map(|x| x.0).collect();
        assert_eq!(s, ["Postgre", "SQL"]);
        let s: Vec<String> = segments("iOS").into_iter().map(|x| x.0).collect();
        assert_eq!(s, ["i", "OS"]);
    }
}
