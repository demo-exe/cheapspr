//! Weighted phoneme edit distance and similarity.

use crate::inventory::{Ph, Phones, ALL, N_PH};
use std::sync::OnceLock;

/// Cost tables: substitution matrix + insertion/deletion cost per phoneme.
pub struct Costs {
    pub sub: [[f32; N_PH]; N_PH],
    pub indel: [f32; N_PH],
    /// `class_sub[c][p]`: cheapest substitution of any phone of coarse class `c` by
    /// phone `p` outside class `c` (`f32::MAX` if `p` is in class `c`).
    pub class_sub: [[f32; N_PH]; N_CLASS],
    /// Cheapest deletion of a phone of coarse class `c`.
    pub class_del: [f32; N_CLASS],
}

/// Number of coarse-class slots (14 used).
pub const N_CLASS: usize = 16;

/// Vowel position (height, backness) for vowel substitution costs.
fn vowel_pos(p: Ph) -> (f32, f32) {
    use Ph::*;
    match p {
        I => (0.0, 0.0),
        Ih => (0.7, 0.2),
        E => (2.0, 0.0),
        Ae => (3.0, 0.0),
        A => (3.0, 1.0),
        Aa => (3.0, 2.0),
        Ah => (2.5, 1.5),
        Ax | Er => (2.0, 1.0),
        Y => (0.3, 1.0),
        U => (0.0, 2.0),
        Uh => (0.7, 1.8),
        O => (2.3, 2.0),
        _ => (1.5, 1.0),
    }
}

/// Costs between "bases" (voiceless representatives / sonorants). Symmetric.
fn base_pair(a: Ph, b: Ph) -> Option<f32> {
    use Ph::*;
    let pairs: &[(Ph, Ph, f32)] = &[
        // sibilant groups: sz / ś / s
        (Sh, Sj, 0.15),
        (S, Sh, 0.35),
        (S, Sj, 0.35),
        // affricates
        (Ch, Tj, 0.15),
        (Ts, Ch, 0.35),
        (Ts, Tj, 0.35),
        (Ts, S, 0.4),
        (Ch, Sh, 0.4),
        (Tj, Sj, 0.4),
        (Ch, Sj, 0.5),
        (Tj, Sh, 0.5),
        (T, Ts, 0.5),
        (T, Ch, 0.5),
        (T, Tj, 0.5),
        (K, Ch, 0.7),
        // dorsal fricatives
        (X, H, 0.15),
        (K, X, 0.45),
        // th
        (Th, T, 0.3),
        (Th, F, 0.3),
        (Th, S, 0.35),
        // labials
        (P, F, 0.55),
        (F, W, 0.35),
        (P, W, 0.7),
        // nasals
        (N, Nj, 0.2),
        (N, Ng, 0.25),
        (Nj, Ng, 0.3),
        (M, N, 0.5),
        (Nj, J, 0.6),
        // liquids / glides
        (L, W, 0.4),
        (R, L, 0.5),
        (R, Sh, 0.55), // Polish rz / ż
        (R, W, 0.7),
        (J, Ch, 0.5), // j ~ dʒ ("jot" vs "jay"); dʒ's base is tʃ
        (J, Sj, 0.7),
        // stops among themselves
        (P, T, 0.7),
        (T, K, 0.7),
        (P, K, 0.75),
        // fricatives among themselves
        (F, S, 0.7),
        (S, X, 0.75),
        (Sh, X, 0.75),
    ];
    for &(x, y, c) in pairs {
        if (x == a && y == b) || (x == b && y == a) {
            return Some(c);
        }
    }
    None
}

fn sub_cost(a: Ph, b: Ph) -> f32 {
    use Ph::*;
    if a == b {
        return 0.0;
    }
    match (a.is_vowel(), b.is_vowel()) {
        (true, true) => {
            if a == Ax || b == Ax {
                return 0.15;
            }
            if (a == Er && b == Ae) || (a == Ae && b == Er) {
                return 0.4;
            }
            let (h1, b1) = vowel_pos(a);
            let (h2, b2) = vowel_pos(b);
            (0.08 + 0.09 * ((h1 - h2).abs() + (b1 - b2).abs())).min(0.45)
        }
        (true, false) | (false, true) => {
            let (v, c) = if a.is_vowel() { (a, b) } else { (b, a) };
            match (c, v) {
                (W, U) | (J, I) => 0.3,
                (W, Uh) | (J, Ih) | (R, Er) => 0.3,
                (W, O) | (J, E) | (J, Y) => 0.6,
                (L, U) | (L, O) => 0.8,
                _ => 1.2,
            }
        }
        (false, false) => {
            let (ba, bb) = (a.devoice(), b.devoice());
            let voicing = if a.is_voiced() != b.is_voiced() {
                0.2
            } else {
                0.0
            };
            if ba == bb {
                return 0.2;
            }
            match base_pair(ba, bb) {
                Some(c) => (c + voicing).min(1.0),
                None => 1.0,
            }
        }
    }
}

fn indel_cost(p: Ph) -> f32 {
    use Ph::*;
    match p {
        Ax => 0.35,
        _ if p.is_vowel() => 0.5,
        W | J => 0.5,
        H => 0.45,
        R => 0.8,
        _ => 1.0,
    }
}

/// Global cost tables (built once).
pub fn costs() -> &'static Costs {
    static C: OnceLock<Costs> = OnceLock::new();
    C.get_or_init(|| {
        let mut sub = [[0.0f32; N_PH]; N_PH];
        let mut indel = [0.0f32; N_PH];
        for &a in ALL.iter() {
            indel[a as usize] = indel_cost(a);
            for &b in ALL.iter() {
                sub[a as usize][b as usize] = sub_cost(a, b);
            }
        }
        // symmetric by construction; make sure
        for i in 0..N_PH {
            for j in 0..N_PH {
                let m = sub[i][j].min(sub[j][i]);
                sub[i][j] = m;
                sub[j][i] = m;
            }
        }
        let mut class_sub = [[f32::MAX; N_PH]; N_CLASS];
        let mut class_del = [f32::MAX; N_CLASS];
        for &a in ALL.iter() {
            let Some(ca) = a.class() else { continue };
            let ca = ca as usize;
            class_del[ca] = class_del[ca].min(indel[a as usize]);
            for &b in ALL.iter() {
                if b.class() != Some(ca as u8) {
                    class_sub[ca][b as usize] = class_sub[ca][b as usize].min(sub[a as usize][b as usize]);
                }
            }
        }
        Costs {
            sub,
            indel,
            class_sub,
            class_del,
        }
    })
}

/// Weighted length (sum of indel costs) — the normalizer of the score.
pub fn weighted_len(p: &[Ph]) -> f32 {
    let c = costs();
    p.iter().map(|&x| c.indel[x as usize]).sum()
}

const MAX_LEN: usize = 48;

/// Weighted edit distance, aborting with `None` once the cost must exceed `max_cost`.
pub fn distance_bounded(a: &[Ph], b: &[Ph], max_cost: f32) -> Option<f32> {
    let c = costs();
    let a = &a[..a.len().min(MAX_LEN)];
    let b = &b[..b.len().min(MAX_LEN)];
    let m = b.len();
    let mut prev = [0.0f32; MAX_LEN + 1];
    let mut cur = [0.0f32; MAX_LEN + 1];
    for j in 1..=m {
        prev[j] = prev[j - 1] + c.indel[b[j - 1] as usize];
    }
    for &pa in a {
        let ia = pa as usize;
        let del = c.indel[ia];
        cur[0] = prev[0] + del;
        let mut row_min = cur[0];
        let sub_row = &c.sub[ia];
        for j in 1..=m {
            let pb = b[j - 1] as usize;
            let v = (prev[j - 1] + sub_row[pb])
                .min(prev[j] + del)
                .min(cur[j - 1] + c.indel[pb]);
            cur[j] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if row_min > max_cost {
            return None;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let d = prev[m];
    (d <= max_cost).then_some(d)
}

/// Up to this many trailing phones of the ASR window may be treated as an
/// inflectional suffix ("grafan|ę", "Tomasz|em", "docker|ze").
pub const MAX_SUFFIX: usize = 3;
/// Cost per skipped suffix phone.
pub const SUFFIX_COST: f32 = 0.25;
/// Threshold increase per unit of weighted length below [`SHORT_NORM`].
pub const SHORT_PENALTY: f32 = 0.05;
/// Pairs whose normalizer is shorter than this get a stricter threshold.
pub const SHORT_NORM: f32 = 4.0;

/// Effective threshold for a pair with normalizer `norm` (short pairs are stricter).
pub fn effective_threshold(thr: f32, norm: f32) -> f32 {
    thr + SHORT_PENALTY * (SHORT_NORM - norm).max(0.0)
}

/// Match score of an ASR window `a` against a term reading `b` (weighted length
/// `wb`), allowing a short trailing suffix of `a` to be skipped cheaply. Returns the
/// best score that passes the (length-dependent) threshold, or `None`.
pub fn match_score(a: &[Ph], b: &[Ph], wb: f32, thr: f32) -> Option<f32> {
    let c = costs();
    let a = &a[..a.len().min(MAX_LEN)];
    let b = &b[..b.len().min(MAX_LEN)];
    let (n, m) = (a.len(), b.len());
    let mut prefix_w = [0.0f32; MAX_LEN + 1];
    for (i, &p) in a.iter().enumerate() {
        prefix_w[i + 1] = prefix_w[i] + c.indel[p as usize];
    }
    let wa = prefix_w[n];
    let max_cost = (1.0 - thr) * wa.max(wb);
    let mut prev = [0.0f32; MAX_LEN + 1];
    let mut cur = [0.0f32; MAX_LEN + 1];
    for j in 1..=m {
        prev[j] = prev[j - 1] + c.indel[b[j - 1] as usize];
    }
    let mut best: Option<f32> = None;
    for (r, &pa) in a.iter().enumerate() {
        let ia = pa as usize;
        let del = c.indel[ia];
        cur[0] = prev[0] + del;
        let mut row_min = cur[0];
        let sub_row = &c.sub[ia];
        for j in 1..=m {
            let pb = b[j - 1] as usize;
            let v = (prev[j - 1] + sub_row[pb])
                .min(prev[j] + del)
                .min(cur[j - 1] + c.indel[pb]);
            cur[j] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if row_min > max_cost {
            return best;
        }
        let consumed = r + 1;
        let skipped = n - consumed;
        if skipped <= MAX_SUFFIX && consumed >= 3 {
            let cost = cur[m] + SUFFIX_COST * skipped as f32;
            let norm = prefix_w[consumed].max(wb);
            let s = score_from(cost, norm, norm);
            if s >= effective_threshold(thr, norm) && best.is_none_or(|b| s > b) {
                best = Some(s);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    best
}

/// Unbounded weighted edit distance.
pub fn distance(a: &[Ph], b: &[Ph]) -> f32 {
    distance_bounded(a, b, f32::MAX).unwrap_or(f32::MAX)
}

/// Similarity in [0, 1]: `1 - distance / max(weighted_len(a), weighted_len(b))`.
pub fn similarity(a: &Phones, b: &Phones) -> f32 {
    score_from(distance(&a.0, &b.0), weighted_len(&a.0), weighted_len(&b.0))
}

pub(crate) fn score_from(d: f32, wa: f32, wb: f32) -> f32 {
    let norm = wa.max(wb);
    if norm <= 0.0 {
        return if d <= 0.0 { 1.0 } else { 0.0 };
    }
    (1.0 - d / norm).clamp(0.0, 1.0)
}

/// Coarse-class profile of a phone sequence, used for a cheap lower bound on the
/// weighted edit distance.
#[derive(Debug, Clone)]
pub struct Profile {
    /// Number of phones per coarse class (saturating).
    pub counts: [u8; N_CLASS],
    /// For each class `c`: the cheapest way a phone of class `c` on the *other* side
    /// can be resolved against this sequence without matching a class-`c` phone —
    /// deletion, or substitution by a phone present here.
    pub best: [f32; N_CLASS],
}

/// Class counts of a phone sequence.
pub fn class_counts(p: &[Ph]) -> [u8; N_CLASS] {
    let mut counts = [0u8; N_CLASS];
    for x in p {
        if let Some(c) = x.class() {
            counts[c as usize] = counts[c as usize].saturating_add(1);
        }
    }
    counts
}

pub fn profile(p: &[Ph]) -> Profile {
    let c = costs();
    let mut present = 0u64;
    for x in p {
        present |= 1 << (*x as u64);
    }
    let mut best = c.class_del;
    for (cls, b) in best.iter_mut().enumerate() {
        let mut bits = present;
        while bits != 0 {
            let ph = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            *b = b.min(c.class_sub[cls][ph]);
        }
        if *b == f32::MAX {
            *b = 0.0;
        }
    }
    Profile {
        counts: class_counts(p),
        best,
    }
}

/// Lower bound on the weighted distance between sequence A (class counts `a`) and
/// sequence B (profile `b`): every surplus class-`c` phone of A must be deleted or
/// substituted by a non-`c` phone of B.
#[inline]
pub fn lower_bound(a: &[u8; N_CLASS], b: &Profile) -> f32 {
    let mut lb = 0.0f32;
    for k in 0..N_CLASS {
        lb += a[k].saturating_sub(b.counts[k]) as f32 * b.best[k];
    }
    lb
}

#[cfg(test)]
mod tests {
    use super::*;
    use Ph::*;

    #[test]
    fn costs_are_sane() {
        let c = costs();
        assert_eq!(c.sub[P as usize][P as usize], 0.0);
        assert!(c.sub[P as usize][B as usize] <= 0.25);
        assert!(c.sub[Sh as usize][Sj as usize] <= 0.2);
        assert!(c.sub[V as usize][W as usize] < 0.5);
        assert!(c.sub[A as usize][E as usize] < 0.5);
        assert!(c.sub[P as usize][S as usize] >= 1.0);
        assert!(c.indel[A as usize] < c.indel[T as usize]);
        assert!(c.class_del.iter().take(14).all(|&d| d > 0.3 && d <= 1.0));
    }

    #[test]
    fn similarity_examples() {
        let a = Phones(vec![V, I, P, I, P, I]);
        let b = Phones(vec![V, I, B, I, P, I]);
        assert!(similarity(&a, &b) > 0.9);
        assert_eq!(similarity(&a, &a), 1.0);
        let c = Phones(vec![K, A, T]);
        assert!(similarity(&a, &c) < 0.3);
        assert!(distance_bounded(&a.0, &c.0, 0.5).is_none());
    }

    #[test]
    fn lower_bound_is_valid() {
        let seqs: Vec<Vec<Ph>> = vec![
            vec![V, I, P, I, P, I],
            vec![F, A, W, P, E, P, E],
            vec![M, A, R, T, I, N],
            vec![M, A, R, Tj, I, N],
            vec![K, U, B, Er, N, E, T, I, Z],
            vec![Sh, Y, M, O, N],
            vec![S, A, J, M, Ax, N],
            vec![T, A, K],
            vec![D, Aa, K, Er],
            vec![Th, R, I, H],
        ];
        for a in &seqs {
            for b in &seqs {
                let d = distance(a, b);
                let lb = lower_bound(&class_counts(a), &profile(b));
                assert!(lb <= d + 1e-5, "{a:?} {b:?} lb={lb} d={d}");
            }
        }
    }

    #[test]
    fn suffix_is_cheap() {
        let term = [G, R, A, F, A, N, A];
        let wb = weighted_len(&term);
        let infl = [G, R, A, F, A, N, A, M, I];
        let s = match_score(&infl, &term, wb, 0.7).unwrap();
        assert!(s > 0.85, "{s}");
        assert_eq!(match_score(&term, &term, wb, 0.7), Some(1.0));
        assert!(match_score(&[K, A, T], &term, wb, 0.7).is_none());
    }
}
