//! Rule-based Polish grapheme-to-phoneme conversion.

use crate::inventory::Ph;

fn is_vowel_letter(c: char) -> bool {
    matches!(c, 'a' | 'ą' | 'e' | 'ę' | 'i' | 'o' | 'ó' | 'u' | 'y')
}

/// Fold foreign Latin letters with diacritics to something Polish rules understand.
fn fold(c: char) -> char {
    match c {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'ô' | 'ò' | 'õ' | 'ö' | 'ø' => 'o',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        'ç' => 'c',
        'ñ' => 'ń',
        'š' => 'ś',
        'ž' => 'ż',
        'č' => 'ć',
        other => other,
    }
}

/// Nasal vowel realisation depending on the following letters.
fn nasal(out: &mut Vec<Ph>, vowel: Ph, rest: &[char], is_e: bool) {
    out.push(vowel);
    let c = rest.first().copied().unwrap_or('\0');
    let c1 = rest.get(1).copied().unwrap_or('\0');
    match c {
        '\0' => {
            if !is_e {
                out.push(Ph::W);
            }
        }
        'p' | 'b' => out.push(Ph::M),
        't' | 'd' => {
            if c == 'd' && (c1 == 'ź' || (c1 == 'z' && rest.get(2) == Some(&'i'))) {
                out.push(Ph::Nj)
            } else {
                out.push(Ph::N)
            }
        }
        'c' if c1 == 'i' => out.push(Ph::Nj),
        'c' if c1 != 'h' => out.push(Ph::N),
        'ć' => out.push(Ph::Nj),
        'k' | 'g' => out.push(Ph::Ng),
        'l' | 'ł' if is_e => {}
        _ => out.push(Ph::W),
    }
}

/// Convert one Polish word to phonemes.
pub fn polish_phones(word: &str) -> Vec<Ph> {
    let s: Vec<char> = word
        .chars()
        .flat_map(|c| c.to_lowercase())
        .map(fold)
        .filter(|c| c.is_alphabetic())
        .collect();
    let n = s.len();
    let at = |k: usize| -> char { s.get(k).copied().unwrap_or('\0') };
    let mut out: Vec<Ph> = Vec::with_capacity(n + 2);
    let mut i = 0;

    // Soft consonant written as C+i: if a vowel follows, `i` only softens.
    // Returns new index.
    fn soft(out: &mut Vec<Ph>, ph: Ph, after_i: usize, next: char) -> usize {
        out.push(ph);
        if !is_vowel_letter(next) {
            out.push(Ph::I);
        }
        after_i
    }

    while i < n {
        let c = s[i];
        let c1 = at(i + 1);
        let c2 = at(i + 2);
        match c {
            'd' if c1 == 'z' => {
                if c2 == 'i' {
                    i = soft(&mut out, Ph::Dj, i + 3, at(i + 3));
                } else {
                    out.push(Ph::Dz);
                    i += 2;
                }
            }
            'd' if c1 == 'ż' => {
                out.push(Ph::Jh);
                i += 2;
            }
            'd' if c1 == 'ź' => {
                out.push(Ph::Dj);
                i += 2;
            }
            'c' if c1 == 'z' => {
                out.push(Ph::Ch);
                i += 2;
            }
            'c' if c1 == 'h' => {
                out.push(Ph::X);
                i += 2;
            }
            'c' if c1 == 'i' => i = soft(&mut out, Ph::Tj, i + 2, c2),
            'c' => {
                out.push(Ph::Ts);
                i += 1;
            }
            's' if c1 == 'z' => {
                out.push(Ph::Sh);
                i += 2;
            }
            's' if c1 == 'i' => i = soft(&mut out, Ph::Sj, i + 2, c2),
            'r' if c1 == 'z' => {
                out.push(Ph::Zh);
                i += 2;
            }
            'z' if c1 == 'i' => i = soft(&mut out, Ph::Zj, i + 2, c2),
            'n' if c1 == 'i' => i = soft(&mut out, Ph::Nj, i + 2, c2),
            'ą' => {
                nasal(&mut out, Ph::O, &s[i + 1..], false);
                i += 1;
            }
            'ę' => {
                nasal(&mut out, Ph::E, &s[i + 1..], true);
                i += 1;
            }
            _ => {
                let ph: &[Ph] = match c {
                    'a' => &[Ph::A],
                    'e' => &[Ph::E],
                    'i' => &[Ph::I],
                    'o' => &[Ph::O],
                    'u' | 'ó' => &[Ph::U],
                    'y' => &[Ph::Y],
                    'b' => &[Ph::B],
                    'd' => &[Ph::D],
                    'f' => &[Ph::F],
                    'g' => &[Ph::G],
                    'h' => &[Ph::X],
                    'j' => &[Ph::J],
                    'k' => &[Ph::K],
                    'l' => &[Ph::L],
                    'ł' => &[Ph::W],
                    'm' => &[Ph::M],
                    'n' => &[Ph::N],
                    'ń' => &[Ph::Nj],
                    'p' => &[Ph::P],
                    'q' => &[Ph::K],
                    'r' => &[Ph::R],
                    's' => &[Ph::S],
                    'ś' => &[Ph::Sj],
                    't' => &[Ph::T],
                    'v' | 'w' => &[Ph::V],
                    'x' => &[Ph::K, Ph::S],
                    'z' => &[Ph::Z],
                    'ż' => &[Ph::Zh],
                    'ź' => &[Ph::Zj],
                    'ć' => &[Ph::Tj],
                    _ => &[],
                };
                out.extend_from_slice(ph);
                // Palatalised labials/velars/l before i+vowel: "biały" → bjawɨ
                if matches!(c, 'p' | 'b' | 'm' | 'f' | 'w' | 'v' | 'k' | 'g' | 'l' | 'h')
                    && c1 == 'i'
                    && is_vowel_letter(c2)
                {
                    out.push(Ph::J);
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
    }
    assimilate(&mut out);
    out
}

/// Final devoicing, regressive voicing assimilation and progressive devoicing of
/// w / rz after voiceless obstruents ("kwiat" → kfjat, "przy" → pʃɨ).
pub fn assimilate(p: &mut [Ph]) {
    let n = p.len();
    // final devoicing of the word-final obstruent cluster
    let mut k = n;
    while k > 0 && p[k - 1].is_obstruent() {
        p[k - 1] = p[k - 1].devoice();
        k -= 1;
    }
    // regressive assimilation (v and ʒ do not trigger it)
    for i in (0..n.saturating_sub(1)).rev() {
        let nx = p[i + 1];
        if p[i].is_obstruent() && nx.is_obstruent() && !matches!(nx, Ph::V | Ph::Zh) {
            p[i] = if nx.is_voiced() {
                p[i].voice()
            } else {
                p[i].devoice()
            };
        }
    }
    // progressive devoicing of v / ʒ
    for i in 1..n {
        if matches!(p[i], Ph::V | Ph::Zh) && p[i - 1].is_obstruent() && !p[i - 1].is_voiced() {
            p[i] = p[i].devoice();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::Phones;

    fn ipa(w: &str) -> String {
        Phones(polish_phones(w)).to_string()
    }

    #[test]
    fn classic_words() {
        assert_eq!(ipa("Szczebrzeszyn"), "ʃtʃɛbʒɛʃɨn");
        assert_eq!(ipa("żółć"), "ʒuwtɕ");
        assert_eq!(ipa("dzień"), "dʑɛɲ");
        assert_eq!(ipa("chrząszcz"), "xʃɔwʃtʃ");
    }

    #[test]
    fn softening_and_devoicing() {
        assert_eq!(ipa("łacina"), "watɕina");
        assert_eq!(ipa("ciocia"), "tɕɔtɕa");
        assert_eq!(ipa("siano"), "ɕanɔ");
        assert_eq!(ipa("dziadek"), "dʑadɛk");
        assert_eq!(ipa("chleb"), "xlɛp");
        assert_eq!(ipa("Szymon"), "ʃɨmɔn");
        assert_eq!(ipa("kwiat"), "kfjat");
        assert_eq!(ipa("przy"), "pʃɨ");
        assert_eq!(ipa("prośba"), "prɔʑba");
        assert_eq!(ipa("dżejson"), "dʒɛjsɔn");
    }

    #[test]
    fn nasals() {
        assert_eq!(ipa("są"), "sɔw");
        assert_eq!(ipa("idę"), "idɛ");
        assert_eq!(ipa("ząb"), "zɔmp");
        assert_eq!(ipa("ręka"), "rɛŋka");
        assert_eq!(ipa("kąt"), "kɔnt");
    }
}
