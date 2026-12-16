//! espeak-ng backend (subprocess) and an IPA → inventory parser.

use crate::g2p::{G2p, Reading, Source};
use crate::inventory::{Ph, Phones};
use crate::Lang;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Parse espeak-ng style IPA into the shared inventory.
///
/// Stress marks, length marks, syllable separators, tie bars and other diacritics are
/// dropped; diphthongs become vowel + glide. Language-switch markers like `(en)` are
/// removed. For Polish, `ts`/`dz` sequences are read as affricates.
pub fn parse_ipa(ipa: &str, lang: Lang) -> Vec<Ph> {
    use Ph::*;
    // strip "(en)", "(pl)" language markers
    let mut cleaned = String::with_capacity(ipa.len());
    let mut depth = 0;
    for c in ipa.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = (depth - 1).max(0),
            _ if depth == 0 => cleaned.push(c),
            _ => {}
        }
    }
    let ch: Vec<char> = cleaned
        .chars()
        .filter(|c| {
            !matches!(
                c,
                'ˈ' | 'ˌ' | 'ː' | 'ˑ' | '.' | '\u{361}' | '\u{35C}' | '\u{329}' | '\u{30D}'
                    | '\u{303}' | '\u{32F}' | '\u{31A}' | '\u{325}' | '\u{30A}' | 'ʰ' | '-'
                    | '_' | '\'' | ',' | '|' | '‖'
            ) && !c.is_whitespace()
        })
        .collect();
    let n = ch.len();
    let at = |k: usize| -> char { ch.get(k).copied().unwrap_or('\0') };
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let c = ch[i];
        let c1 = at(i + 1);
        let two: Option<&[Ph]> = match (c, c1) {
            ('t', 'ʃ') => Some(&[Ch]),
            ('d', 'ʒ') => Some(&[Jh]),
            ('t', 'ɕ') => Some(&[Tj]),
            ('d', 'ʑ') => Some(&[Dj]),
            ('t', 's') if lang == Lang::Pl => Some(&[Ts]),
            ('d', 'z') if lang == Lang::Pl => Some(&[Dz]),
            ('a', 'ɪ') | ('a', 'j') => Some(&[A, J]),
            ('e', 'ɪ') => Some(&[E, J]),
            ('o', 'ʊ') | ('ə', 'ʊ') => Some(&[O, W]),
            ('a', 'ʊ') => Some(&[A, W]),
            ('ɔ', 'ɪ') => Some(&[O, J]),
            ('ɪ', 'ə') => Some(&[Ih, Ax]),
            ('e', 'ə') | ('ɛ', 'ə') => Some(&[E, Ax]),
            ('ʊ', 'ə') => Some(&[Uh, Ax]),
            _ => None,
        };
        if let Some(p) = two {
            out.extend_from_slice(p);
            i += 2;
            continue;
        }
        let one: &[Ph] = match c {
            'p' => &[P],
            'b' => &[B],
            't' => &[T],
            'd' => &[D],
            'k' | 'c' => &[K],
            'g' | 'ɡ' | 'ɟ' => &[G],
            'f' => &[F],
            'v' => &[V],
            's' => &[S],
            'z' => &[Z],
            'ʃ' | 'ʂ' => &[Sh],
            'ʒ' | 'ʐ' => &[Zh],
            'ɕ' => &[Sj],
            'ʑ' => &[Zj],
            'x' | 'ç' => &[X],
            'h' | 'ɦ' => &[H],
            'θ' => &[Th],
            'ð' => &[Dh],
            'm' | 'ɱ' => &[M],
            'n' => &[N],
            'ɲ' => &[Nj],
            'ŋ' => &[Ng],
            'l' | 'ɫ' | 'ʎ' => &[L],
            'w' | 'ʍ' => &[W],
            'r' | 'ɹ' | 'ɻ' | 'ʁ' => &[R],
            'ɾ' => {
                if lang == Lang::Pl {
                    &[R]
                } else {
                    &[D]
                }
            }
            'j' | 'ʲ' => &[J],
            'a' | 'ɐ' | 'ä' => {
                if c == 'ɐ' && lang == Lang::En {
                    &[Ax]
                } else {
                    &[A]
                }
            }
            'e' | 'ɛ' => &[E],
            'i' => &[I],
            'o' | 'ɔ' | 'ɒ' => &[O],
            'u' | 'ɯ' => &[U],
            'ɨ' | 'ɘ' => &[Y],
            'ɪ' | 'ᵻ' => &[Ih],
            'ʊ' => &[Uh],
            'ʌ' => &[Ah],
            'ə' => &[Ax],
            'æ' => &[Ae],
            'ɑ' => &[Aa],
            'ɚ' | 'ɝ' | 'ɜ' => &[Er],
            _ => &[],
        };
        out.extend_from_slice(one);
        i += 1;
    }
    out
}

/// G2P backend calling the `espeak-ng` binary.
#[derive(Debug, Clone)]
pub struct EspeakG2p {
    binary: PathBuf,
}

impl EspeakG2p {
    /// Returns a backend if `espeak-ng` is runnable.
    pub fn detect() -> Option<Self> {
        Self::with_binary("espeak-ng")
    }

    pub fn with_binary(bin: impl Into<PathBuf>) -> Option<Self> {
        let binary = bin.into();
        let ok = Command::new(&binary)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        ok.then_some(EspeakG2p { binary })
    }

    fn voice(lang: Lang) -> &'static str {
        match lang {
            Lang::Pl => "pl",
            Lang::En => "en-us",
        }
    }

    /// Run espeak once with one word per line (each terminated by a period so that
    /// espeak emits one output line per word). Returns raw IPA lines.
    fn run_batch(&self, words: &[&str], lang: Lang) -> Option<Vec<String>> {
        let mut child = Command::new(&self.binary)
            .args(["-q", "--ipa", "-v", Self::voice(lang)])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        {
            let mut stdin = child.stdin.take()?;
            let mut input = String::new();
            for w in words {
                input.push_str(w);
                input.push_str(".\n");
            }
            stdin.write_all(input.as_bytes()).ok()?;
        }
        let out = child.wait_with_output().ok()?;
        if !out.status.success() {
            return None;
        }
        Some(
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect(),
        )
    }

    fn run_single(&self, word: &str, lang: Lang) -> Option<String> {
        let out = Command::new(&self.binary)
            .args(["-q", "--ipa", "-v", Self::voice(lang), word])
            .stderr(Stdio::null())
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    }

    /// Raw IPA for many words (one process call when possible).
    pub fn ipa_batch(&self, words: &[&str], lang: Lang) -> Vec<Option<String>> {
        let clean: Vec<String> = words
            .iter()
            .map(|w| {
                w.chars()
                    .filter(|c| c.is_alphanumeric() || *c == '\'' || *c == ' ')
                    .collect()
            })
            .collect();
        let refs: Vec<&str> = clean.iter().map(|s| s.as_str()).collect();
        if refs.is_empty() {
            return Vec::new();
        }
        if let Some(lines) = self.run_batch(&refs, lang) {
            if lines.len() == refs.len() {
                return lines.into_iter().map(Some).collect();
            }
        }
        // Some word produced no line or several. Halve to isolate it: one process per word is slow.
        if refs.len() == 1 {
            return vec![self.run_single(refs[0], lang)];
        }
        let (a, b) = refs.split_at(refs.len() / 2);
        let mut out = self.ipa_batch(a, lang);
        out.extend(self.ipa_batch(b, lang));
        out
    }
}

impl G2p for EspeakG2p {
    fn name(&self) -> String {
        "espeak-ng".into()
    }

    fn word(&self, word: &str, lang: Lang) -> Vec<Reading> {
        self.words(&[word], lang).pop().unwrap_or_default()
    }

    fn words(&self, words: &[&str], lang: Lang) -> Vec<Vec<Reading>> {
        self.ipa_batch(words, lang)
            .into_iter()
            .map(|ipa| {
                ipa.map(|s| parse_ipa(&s, lang))
                    .filter(|p| !p.is_empty())
                    .map(|p| {
                        vec![Reading {
                            phones: Phones(p),
                            lang,
                            source: Source::Espeak,
                        }]
                    })
                    .unwrap_or_default()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str, l: Lang) -> String {
        Phones(parse_ipa(s, l)).to_string()
    }

    #[test]
    fn espeak_samples() {
        assert_eq!(p("ʃtʃɛbʒˈɛʃɨn", Lang::Pl), "ʃtʃɛbʒɛʃɨn");
        assert_eq!(p("kˌuːbɚnˈɛtiːz", Lang::En), "kubɝnɛtiz");
        assert_eq!(p("mˈɑːɹtɪn", Lang::En), "mɑrtɪn");
        assert_eq!(p("vˌiːpˌiːˈɛn", Lang::En), "vipiɛn");
        assert_eq!(p("dʒˈeɪsən", Lang::En), "dʒɛjsən");
        assert_eq!(p("(en)dʒˈeɪsən(pl)", Lang::Pl), "dʒɛjsən");
        assert_eq!(p("tsˈɛna", Lang::Pl), "tsɛna");
        assert_eq!(p("kˈæts", Lang::En), "kæts");
        assert_eq!(p("t͡ɕˈɔ t͡ɕa", Lang::Pl), "tɕɔtɕa");
        assert_eq!(p("ʒˈuwtɕ", Lang::Pl), "ʒuwtɕ");
        assert_eq!(p("ɡɹəfˈɑːnə", Lang::En), "grəfɑnə");
    }

    #[test]
    fn detect_does_not_panic() {
        let _ = EspeakG2p::detect();
        assert!(EspeakG2p::with_binary("/nonexistent/espeak-ng-xyz").is_none());
    }
}
