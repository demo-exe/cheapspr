//! Shared Polish + English phoneme inventory.
//!
//! Diphthongs are represented as vowel + glide sequences (`eɪ` = `ɛ j`, `aɪ` = `a j`,
//! `oʊ` = `ɔ w`, `aʊ` = `a w`), which lines up nicely with Polish orthography
//! ("dżej", "ow", "aj").

use std::fmt;

/// One phoneme of the shared inventory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
#[repr(u8)]
pub enum Ph {
    // --- obstruents ---
    P,
    B,
    T,
    D,
    K,
    G,
    F,
    V,
    S,
    Z,
    /// ʃ (Polish sz, English sh)
    Sh,
    /// ʒ (Polish ż/rz, English zh)
    Zh,
    /// ɕ (Polish ś/si)
    Sj,
    /// ʑ (Polish ź/zi)
    Zj,
    /// ts (Polish c)
    Ts,
    /// dz (Polish dz)
    Dz,
    /// tʃ (Polish cz, English ch)
    Ch,
    /// dʒ (Polish dż, English j)
    Jh,
    /// tɕ (Polish ć/ci)
    Tj,
    /// dʑ (Polish dź/dzi)
    Dj,
    /// x (Polish ch/h)
    X,
    /// h (English h)
    H,
    /// θ
    Th,
    /// ð
    Dh,
    // --- sonorants ---
    M,
    N,
    /// ɲ (Polish ń/ni)
    Nj,
    /// ŋ
    Ng,
    L,
    /// w glide (Polish ł, English w)
    W,
    /// r / ɹ
    R,
    /// j glide
    J,
    // --- vowels ---
    /// a (Polish a)
    A,
    /// ɛ (Polish e, English EH)
    E,
    /// i
    I,
    /// ɔ (Polish o, English AO)
    O,
    /// u
    U,
    /// ɨ (Polish y)
    Y,
    /// æ
    Ae,
    /// ʌ
    Ah,
    /// ɑ
    Aa,
    /// ə
    Ax,
    /// ɪ
    Ih,
    /// ʊ
    Uh,
    /// ɝ
    Er,
}

/// Number of phonemes in the inventory.
pub const N_PH: usize = 45;

/// All phonemes, indexable by `ph as usize`.
pub const ALL: [Ph; N_PH] = [
    Ph::P,
    Ph::B,
    Ph::T,
    Ph::D,
    Ph::K,
    Ph::G,
    Ph::F,
    Ph::V,
    Ph::S,
    Ph::Z,
    Ph::Sh,
    Ph::Zh,
    Ph::Sj,
    Ph::Zj,
    Ph::Ts,
    Ph::Dz,
    Ph::Ch,
    Ph::Jh,
    Ph::Tj,
    Ph::Dj,
    Ph::X,
    Ph::H,
    Ph::Th,
    Ph::Dh,
    Ph::M,
    Ph::N,
    Ph::Nj,
    Ph::Ng,
    Ph::L,
    Ph::W,
    Ph::R,
    Ph::J,
    Ph::A,
    Ph::E,
    Ph::I,
    Ph::O,
    Ph::U,
    Ph::Y,
    Ph::Ae,
    Ph::Ah,
    Ph::Aa,
    Ph::Ax,
    Ph::Ih,
    Ph::Uh,
    Ph::Er,
];

impl Ph {
    /// IPA-ish symbol.
    pub fn ipa(self) -> &'static str {
        use Ph::*;
        match self {
            P => "p",
            B => "b",
            T => "t",
            D => "d",
            K => "k",
            G => "g",
            F => "f",
            V => "v",
            S => "s",
            Z => "z",
            Sh => "ʃ",
            Zh => "ʒ",
            Sj => "ɕ",
            Zj => "ʑ",
            Ts => "ts",
            Dz => "dz",
            Ch => "tʃ",
            Jh => "dʒ",
            Tj => "tɕ",
            Dj => "dʑ",
            X => "x",
            H => "h",
            Th => "θ",
            Dh => "ð",
            M => "m",
            N => "n",
            Nj => "ɲ",
            Ng => "ŋ",
            L => "l",
            W => "w",
            R => "r",
            J => "j",
            A => "a",
            E => "ɛ",
            I => "i",
            O => "ɔ",
            U => "u",
            Y => "ɨ",
            Ae => "æ",
            Ah => "ʌ",
            Aa => "ɑ",
            Ax => "ə",
            Ih => "ɪ",
            Uh => "ʊ",
            Er => "ɝ",
        }
    }

    pub fn is_vowel(self) -> bool {
        (self as u8) >= (Ph::A as u8)
    }

    /// Obstruents participate in voicing assimilation / final devoicing.
    pub fn is_obstruent(self) -> bool {
        (self as u8) <= (Ph::Dh as u8)
    }

    /// Voiced? (sonorants and vowels count as voiced)
    pub fn is_voiced(self) -> bool {
        use Ph::*;
        !matches!(
            self,
            P | T | K | F | S | Sh | Sj | Ts | Ch | Tj | X | H | Th
        )
    }

    /// Voiceless counterpart of an obstruent (identity for others).
    pub fn devoice(self) -> Ph {
        use Ph::*;
        match self {
            B => P,
            D => T,
            G => K,
            V => F,
            Z => S,
            Zh => Sh,
            Zj => Sj,
            Dz => Ts,
            Jh => Ch,
            Dj => Tj,
            Dh => Th,
            o => o,
        }
    }

    /// Voiced counterpart of an obstruent (identity for others).
    pub fn voice(self) -> Ph {
        use Ph::*;
        match self {
            P => B,
            T => D,
            K => G,
            F => V,
            S => Z,
            Sh => Zh,
            Sj => Zj,
            Ts => Dz,
            Ch => Jh,
            Tj => Dj,
            Th => Dh,
            X => X, // [ɣ] not in inventory
            o => o,
        }
    }

    /// Coarse class used for prefiltering. `None` for vowels and glides.
    pub fn class(self) -> Option<u8> {
        use Ph::*;
        Some(match self {
            P | B => 0,
            T | D => 1,
            K | G => 2,
            F | V => 3,
            S | Z => 4,
            Sh | Zh | Sj | Zj => 5,
            Ts | Dz => 6,
            Ch | Jh | Tj | Dj => 7,
            X | H => 8,
            M => 9,
            N | Nj | Ng => 10,
            L => 11,
            R => 12,
            Th | Dh => 13,
            _ => return None,
        })
    }

    /// One character per coarse class (vowels → 'a', w → 'w', j → 'j').
    pub fn coarse_char(self) -> char {
        match self.class() {
            Some(c) => b"PTKFSQCJHMNLR0"[c as usize] as char,
            None => match self {
                Ph::W => 'w',
                Ph::J => 'j',
                _ => 'a',
            },
        }
    }
}

/// A phoneme sequence. `Display` renders IPA-ish text; serializes as that string.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default, PartialOrd, Ord)]
pub struct Phones(pub Vec<Ph>);

impl Phones {
    pub fn new(v: Vec<Ph>) -> Self {
        Phones(v)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn ipa(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for Phones {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for p in &self.0 {
            f.write_str(p.ipa())?;
        }
        Ok(())
    }
}

impl serde::Serialize for Phones {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

/// Coarse class string of a phoneme sequence (consecutive vowels collapsed to one `a`).
pub fn coarse_key(p: &Phones) -> String {
    let mut s = String::with_capacity(p.len());
    let mut last_vowel = false;
    for &ph in &p.0 {
        if ph.is_vowel() {
            if !last_vowel {
                s.push('a');
            }
            last_vowel = true;
        } else {
            s.push(ph.coarse_char());
            last_vowel = false;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_table_is_ordered() {
        for (i, p) in ALL.iter().enumerate() {
            assert_eq!(*p as usize, i);
        }
        assert!(Ph::A.is_vowel() && Ph::Er.is_vowel() && !Ph::J.is_vowel());
        assert!(Ph::Dh.is_obstruent() && !Ph::M.is_obstruent());
    }

    #[test]
    fn display_and_coarse() {
        let p = Phones(vec![Ph::Sh, Ph::Ch, Ph::E, Ph::B]);
        assert_eq!(p.to_string(), "ʃtʃɛb");
        assert_eq!(coarse_key(&p), "QJaP");
    }
}
