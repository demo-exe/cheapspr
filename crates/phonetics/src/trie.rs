//! Storage of term readings in a phoneme trie, searched with a row-per-node weighted
//! edit-distance DP (shared prefixes are computed once, hopeless subtrees pruned).

use crate::distance::{costs, effective_threshold, MAX_SUFFIX, SUFFIX_COST};
use crate::inventory::Ph;
use crate::Lang;

/// Longest phone sequence considered (longer ones are truncated).
pub const MAX_PHONES: usize = 48;

#[derive(Debug, Clone)]
pub(crate) struct TermReading {
    pub term_id: i64,
    pub form_idx: u16,
    pub lang: Lang,
    pub phones: Box<[Ph]>,
    pub wlen: f32,
    node: u32,
}

#[derive(Debug, Clone)]
struct Node {
    ph: Ph,
    children: Vec<u32>,
    /// reading ids ending at this node
    readings: Vec<u32>,
    /// min / max weighted length of readings in this subtree (may be stale after
    /// removals, which only makes pruning more conservative)
    min_wl: f32,
    max_wl: f32,
}

/// Parameters of one trie scan.
pub(crate) struct ScanParams {
    pub threshold: f32,
    /// Accept term readings with weighted length in `[lo, hi]`.
    pub lo: f32,
    pub hi: f32,
    /// Minimum phones of a term reading.
    pub min_phones: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct TermStore {
    nodes: Vec<Node>,
    readings: Vec<Option<TermReading>>,
    free: Vec<u32>,
    max_depth: usize,
}

impl Default for TermStore {
    fn default() -> Self {
        TermStore {
            nodes: vec![Node {
                ph: Ph::A,
                children: Vec::new(),
                readings: Vec::new(),
                min_wl: f32::MAX,
                max_wl: 0.0,
            }],
            readings: Vec::new(),
            free: Vec::new(),
            max_depth: 0,
        }
    }
}

impl TermStore {
    pub fn insert(&mut self, term_id: i64, form_idx: u16, lang: Lang, phones: Vec<Ph>, wlen: f32) {
        let mut phones = phones;
        phones.truncate(MAX_PHONES);
        let mut node = 0usize;
        self.touch(node, wlen);
        for &p in &phones {
            let next = self.nodes[node]
                .children
                .iter()
                .copied()
                .find(|&c| self.nodes[c as usize].ph == p);
            node = match next {
                Some(c) => c as usize,
                None => {
                    self.nodes.push(Node {
                        ph: p,
                        children: Vec::new(),
                        readings: Vec::new(),
                        min_wl: f32::MAX,
                        max_wl: 0.0,
                    });
                    let id = (self.nodes.len() - 1) as u32;
                    self.nodes[node].children.push(id);
                    id as usize
                }
            };
            self.touch(node, wlen);
        }
        self.max_depth = self.max_depth.max(phones.len());
        let r = TermReading {
            term_id,
            form_idx,
            lang,
            phones: phones.into_boxed_slice(),
            wlen,
            node: node as u32,
        };
        let id = match self.free.pop() {
            Some(id) => {
                self.readings[id as usize] = Some(r);
                id
            }
            None => {
                self.readings.push(Some(r));
                (self.readings.len() - 1) as u32
            }
        };
        self.nodes[node].readings.push(id);
    }

    fn touch(&mut self, node: usize, wlen: f32) {
        let n = &mut self.nodes[node];
        n.min_wl = n.min_wl.min(wlen);
        n.max_wl = n.max_wl.max(wlen);
    }

    pub fn remove_term(&mut self, term_id: i64) {
        for id in 0..self.readings.len() {
            let Some(r) = &self.readings[id] else { continue };
            if r.term_id != term_id {
                continue;
            }
            let node = r.node as usize;
            self.nodes[node].readings.retain(|&x| x as usize != id);
            self.readings[id] = None;
            self.free.push(id as u32);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &TermReading> {
        self.readings.iter().flatten()
    }

    /// Score `window` against all stored readings; calls `f(reading, score)` for each
    /// reading passing the (length-dependent) threshold. Trailing window phones (up
    /// to [`MAX_SUFFIX`]) may be skipped as an inflectional suffix.
    pub fn scan(&self, window: &[Ph], p: &ScanParams, mut f: impl FnMut(&TermReading, f32)) {
        let c = costs();
        let w = &window[..window.len().min(MAX_PHONES)];
        let l = w.len();
        if l < p.min_phones || self.nodes[0].children.is_empty() {
            return;
        }
        let cols = l + 1;
        let mut prefix_w = [0.0f32; MAX_PHONES + 1];
        for (j, &x) in w.iter().enumerate() {
            prefix_w[j + 1] = prefix_w[j] + c.indel[x as usize];
        }
        let wl = prefix_w[l];
        let mut rows = vec![0.0f32; (self.max_depth + 1) * cols];
        rows[..cols].copy_from_slice(&prefix_w[..cols]);
        let max_skip = MAX_SUFFIX.min(l.saturating_sub(p.min_phones));

        let mut stack: Vec<(u32, usize)> = self.nodes[0].children.iter().map(|&ch| (ch, 1)).collect();
        while let Some((nid, depth)) = stack.pop() {
            let node = &self.nodes[nid as usize];
            if node.max_wl < p.lo || node.min_wl > p.hi {
                continue;
            }
            let (head, tail) = rows.split_at_mut(depth * cols);
            let parent = &head[(depth - 1) * cols..];
            let row = &mut tail[..cols];
            let ia = node.ph as usize;
            let del = c.indel[ia];
            let sub_row = &c.sub[ia];
            row[0] = parent[0] + del;
            let mut row_min = row[0];
            for j in 1..cols {
                let pb = w[j - 1] as usize;
                let v = (parent[j - 1] + sub_row[pb])
                    .min(parent[j] + del)
                    .min(row[j - 1] + c.indel[pb]);
                row[j] = v;
                row_min = row_min.min(v);
            }
            let max_cost = (1.0 - p.threshold) * wl.max(node.max_wl);
            if row_min > max_cost {
                continue;
            }
            if depth >= p.min_phones {
                for &rid in &node.readings {
                    let Some(r) = &self.readings[rid as usize] else { continue };
                    if r.wlen < p.lo || r.wlen > p.hi {
                        continue;
                    }
                    let mut best: Option<f32> = None;
                    for s in 0..=max_skip {
                        let cost = row[l - s] + SUFFIX_COST * s as f32;
                        let norm = prefix_w[l - s].max(r.wlen);
                        if norm <= 0.0 {
                            continue;
                        }
                        let score = (1.0 - cost / norm).clamp(0.0, 1.0);
                        if score >= effective_threshold(p.threshold, norm)
                            && best.is_none_or(|b| score > b)
                        {
                            best = Some(score);
                        }
                    }
                    if let Some(score) = best {
                        f(r, score);
                    }
                }
            }
            if depth < self.max_depth {
                stack.extend(node.children.iter().map(|&ch| (ch, depth + 1)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{match_score, weighted_len};
    use Ph::*;

    #[test]
    fn trie_scan_agrees_with_direct_scoring() {
        let terms: Vec<Vec<Ph>> = vec![
            vec![V, I, P, I, P, I],
            vec![F, A, W, P, E, P, E],
            vec![M, A, R, Tj, I, N],
            vec![M, A, R, T, Ax, N],
            vec![K, U, B, Er, N, E, T, I, Z],
            vec![Sh, Y, M, O, N],
            vec![G, R, A, F, A, N, A],
        ];
        let mut store = TermStore::default();
        for (i, t) in terms.iter().enumerate() {
            store.insert(i as i64, 0, Lang::En, t.clone(), weighted_len(t));
        }
        let windows: Vec<Vec<Ph>> = vec![
            vec![V, U, P, E, P, E],
            vec![M, A, R, T, I, N],
            vec![G, R, A, F, A, N, E, M],
            vec![K, U, B, E, R, N, E, T, E, S],
            vec![T, A, K],
        ];
        for w in &windows {
            let wl = weighted_len(w);
            let params = ScanParams {
                threshold: 0.6,
                lo: 0.0,
                hi: f32::MAX,
                min_phones: 3,
            };
            let mut got: Vec<(i64, f32)> = Vec::new();
            store.scan(w, &params, |r, s| got.push((r.term_id, s)));
            got.sort_by_key(|x| x.0);
            let mut want: Vec<(i64, f32)> = Vec::new();
            for (i, t) in terms.iter().enumerate() {
                if let Some(s) = match_score(w, t, weighted_len(t), 0.6) {
                    want.push((i as i64, s));
                }
            }
            assert_eq!(got.len(), want.len(), "{w:?} wl={wl} {got:?} {want:?}");
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.0, b.0);
                assert!((a.1 - b.1).abs() < 1e-4, "{a:?} {b:?}");
            }
        }
        store.remove_term(2);
        let mut n = 0;
        store.scan(&[M, A, R, Tj, I, N], &ScanParams { threshold: 0.9, lo: 0.0, hi: 99.0, min_phones: 3 }, |r, _| {
            assert_ne!(r.term_id, 2);
            n += 1;
        });
        assert_eq!(store.iter().count(), 6);
        let _ = n;
    }
}
