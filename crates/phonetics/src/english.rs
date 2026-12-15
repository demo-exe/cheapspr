//! English G2P: embedded CMUdict (lazily parsed once) + simple letter-to-sound fallback.

use crate::inventory::Ph;
use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

static CMUDICT_GZ: &[u8] = include_bytes!("../data/cmudict.dict.gz");

type Dict = HashMap<Box<str>, Vec<Box<[Ph]>>>;

fn dict() -> &'static Dict {
    static DICT: OnceLock<Dict> = OnceLock::new();
    DICT.get_or_init(|| {
        let mut text = String::new();
        flate2::read::GzDecoder::new(CMUDICT_GZ)
            .read_to_string(&mut text)
            .expect("embedded cmudict is valid gzip/utf-8");
        let mut map: Dict = HashMap::with_capacity(130_000);
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let mut it = line.split_whitespace();
            let Some(word) = it.next() else { continue };
            let word = match word.find('(') {
                Some(p) => &word[..p],
                None => word,
            };
            let mut phones = Vec::with_capacity(8);
            for a in it {
                phones.extend_from_slice(arpabet(a));
            }
            if phones.is_empty() {
                continue;
            }
            map.entry(word.into())
                .or_default()
                .push(phones.into_boxed_slice());
        }
        map
    })
}

/// Look up a word in CMUdict (case-insensitive). Returns all pronunciations.
pub fn cmudict_lookup(word: &str) -> Option<Vec<Vec<Ph>>> {
    let w = word.to_lowercase().replace('’', "'");
    dict()
        .get(w.as_str())
        .map(|v| v.iter().map(|p| p.to_vec()).collect())
}

/// Map one ARPAbet symbol (with optional stress digit) into the inventory.
pub fn arpabet(sym: &str) -> &'static [Ph] {
    use Ph::*;
    let (base, stress) = match sym.as_bytes().last() {
        Some(d) if d.is_ascii_digit() => (&sym[..sym.len() - 1], *d - b'0'),
        _ => (sym, 1),
    };
    match base {
        "AA" => &[Aa],
        "AE" => &[Ae],
        "AH" => {
            if stress == 0 {
                &[Ax]
            } else {
                &[Ah]
            }
        }
        "AO" => &[O],
        "AW" => &[A, W],
        "AY" => &[A, J],
        "EH" => &[E],
        "ER" => &[Er],
        "EY" => &[E, J],
        "IH" => &[Ih],
        "IY" => &[I],
        "OW" => &[O, W],
        "OY" => &[O, J],
        "UH" => &[Uh],
        "UW" => &[U],
        "B" => &[B],
        "CH" => &[Ch],
        "D" => &[D],
        "DH" => &[Dh],
        "F" => &[F],
        "G" => &[G],
        "HH" => &[H],
        "JH" => &[Jh],
        "K" => &[K],
        "L" => &[L],
        "M" => &[M],
        "N" => &[N],
        "NG" => &[Ng],
        "P" => &[P],
        "R" => &[R],
        "S" => &[S],
        "SH" => &[Sh],
        "T" => &[T],
        "TH" => &[Th],
        "V" => &[V],
        "W" => &[W],
        "Y" => &[J],
        "Z" => &[Z],
        "ZH" => &[Zh],
        _ => &[],
    }
}

/// Convert a space-separated ARPAbet string.
pub fn arpabet_str(s: &str) -> Vec<Ph> {
    s.split_whitespace()
        .flat_map(|a| arpabet(a).iter().copied())
        .collect()
}

fn is_v(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

/// Very simple English letter-to-sound rules for out-of-vocabulary words.
pub fn english_lts(word: &str) -> Vec<Ph> {
    use Ph::*;
    let w: Vec<char> = word
        .chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| match c {
            'ą' | 'á' | 'à' | 'ä' => 'a',
            'ę' | 'é' | 'è' | 'ë' => 'e',
            'ó' | 'ö' | 'ô' => 'o',
            'ü' | 'ú' => 'u',
            'ł' => 'l',
            'ś' => 's',
            'ź' | 'ż' => 'z',
            'ć' => 'c',
            'ń' => 'n',
            o => o,
        })
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    let n = w.len();
    let at = |k: usize| -> char { w.get(k).copied().unwrap_or('\0') };
    let starts = |i: usize, pat: &str| -> bool {
        let p: Vec<char> = pat.chars().collect();
        i + p.len() <= n && w[i..i + p.len()] == p[..]
    };
    let mut out = Vec::with_capacity(n + 2);
    let mut i = 0;
    while i < n {
        let c = w[i];
        // multi-letter patterns
        let multi: Option<(&[Ph], usize)> = if starts(i, "tion") {
            Some((&[Sh, Ax, N], 4))
        } else if starts(i, "sion") {
            Some((&[Zh, Ax, N], 4))
        } else if starts(i, "igh") {
            Some((&[A, J], 3))
        } else if starts(i, "tch") {
            Some((&[Ch], 3))
        } else if starts(i, "sch") {
            Some((&[S, K], 3))
        } else if starts(i, "ch") {
            Some((&[Ch], 2))
        } else if starts(i, "sh") {
            Some((&[Sh], 2))
        } else if starts(i, "th") {
            Some((&[Th], 2))
        } else if starts(i, "ph") {
            Some((&[F], 2))
        } else if starts(i, "wh") {
            Some((&[W], 2))
        } else if starts(i, "ck") {
            Some((&[K], 2))
        } else if starts(i, "ng") {
            Some((&[Ng], 2))
        } else if starts(i, "qu") {
            Some((&[K, W], 2))
        } else if starts(i, "gh") {
            Some((&[], 2))
        } else if i == 0 && starts(i, "kn") {
            Some((&[N], 2))
        } else if i == 0 && starts(i, "wr") {
            Some((&[R], 2))
        } else if starts(i, "ee") || starts(i, "ea") || starts(i, "ie") {
            Some((&[I], 2))
        } else if starts(i, "oo") {
            Some((&[U], 2))
        } else if starts(i, "ou") || starts(i, "ow") {
            Some((&[A, W], 2))
        } else if starts(i, "ai") || starts(i, "ay") || starts(i, "ei") || starts(i, "ey") {
            Some((&[E, J], 2))
        } else if starts(i, "oa") {
            Some((&[O, W], 2))
        } else if starts(i, "oi") || starts(i, "oy") {
            Some((&[O, J], 2))
        } else if starts(i, "au") || starts(i, "aw") {
            Some((&[O], 2))
        } else if starts(i, "ue") || starts(i, "ew") {
            Some((&[U], 2))
        } else if is_v(c) && c != 'y' && at(i + 1) == 'r' && !is_v(at(i + 2)) {
            match c {
                'a' => Some((&[Aa, R], 2)),
                'o' => Some((&[O, R], 2)),
                _ => Some((&[Er], 2)),
            }
        } else {
            None
        };
        if let Some((ph, len)) = multi {
            out.extend_from_slice(ph);
            i += len;
            continue;
        }
        if is_v(c) && c != 'y' {
            // magic e: V C e#
            let magic = i + 2 == n - 1 && !is_v(at(i + 1)) && at(i + 2) == 'e';
            let ph: &[Ph] = if magic {
                match c {
                    'a' => &[E, J],
                    'e' => &[I],
                    'i' => &[A, J],
                    'o' => &[O, W],
                    _ => &[J, U],
                }
            } else {
                match c {
                    'a' => &[Ae],
                    'e' if i == n - 1 && n > 2 => &[],
                    'e' => &[E],
                    'i' => &[Ih],
                    'o' => &[Aa],
                    _ => &[Ah],
                }
            };
            out.extend_from_slice(ph);
            i += 1;
            continue;
        }
        // skip doubled consonants
        if at(i + 1) == c {
            i += 1;
            continue;
        }
        let nx = at(i + 1);
        let ph: &[Ph] = match c {
            'y' => {
                if i == 0 && is_v(nx) {
                    &[J]
                } else if i == n - 1 && n > 2 {
                    &[I]
                } else {
                    &[Ih]
                }
            }
            'c' => {
                if matches!(nx, 'e' | 'i' | 'y') {
                    &[S]
                } else {
                    &[K]
                }
            }
            'g' => {
                if matches!(nx, 'e' | 'i' | 'y') && i > 0 {
                    &[Jh]
                } else {
                    &[G]
                }
            }
            'j' => &[Jh],
            'x' => {
                if i == 0 {
                    &[Z]
                } else {
                    &[K, S]
                }
            }
            'q' => &[K],
            'b' => &[B],
            'd' => &[D],
            'f' => &[F],
            'h' => &[H],
            'k' => &[K],
            'l' => &[L],
            'm' => &[M],
            'n' => &[N],
            'p' => &[P],
            'r' => &[R],
            's' => &[S],
            't' => &[T],
            'v' => &[V],
            'w' => &[W],
            'z' => &[Z],
            _ => &[],
        };
        out.extend_from_slice(ph);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::Phones;

    fn first(w: &str) -> String {
        Phones(cmudict_lookup(w).unwrap()[0].clone()).to_string()
    }

    #[test]
    fn cmudict_basic() {
        assert_eq!(first("martin"), "mɑrtən");
        assert_eq!(first("Jason"), "dʒɛjsən");
        assert_eq!(first("orca"), "ɔrkə");
        assert!(cmudict_lookup("martin").unwrap().len() >= 2);
        assert!(cmudict_lookup("don't").is_some());
        assert!(cmudict_lookup("zzqxj").is_none());
    }

    #[test]
    fn lts_fallback() {
        assert_eq!(Phones(english_lts("grafana")).to_string(), "græfænæ");
        assert_eq!(Phones(english_lts("kubernetes")).to_string(), "kʌbɝnɛtɛs");
        assert_eq!(Phones(english_lts("make")).to_string(), "mɛjk");
    }
}
