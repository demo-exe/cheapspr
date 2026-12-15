//! Word tokenizer with byte offsets.

/// A word token of the input text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    pub start: usize,
    pub end: usize,
    pub text: &'a str,
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric()
}

/// Split text into words: runs of letters (incl. diacritics) and digits. Internal
/// apostrophes (`don't`, `Tomasz's`) stay inside a word; hyphens, punctuation and
/// whitespace separate words.
pub fn tokenize(text: &str) -> Vec<Token<'_>> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for (k, &(i, c)) in chars.iter().enumerate() {
        let inside = if is_word_char(c) {
            true
        } else if (c == '\'' || c == '’') && start.is_some() {
            chars.get(k + 1).is_some_and(|&(_, n)| n.is_alphabetic())
        } else {
            false
        };
        match (inside, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push(Token {
                    start: s,
                    end: i,
                    text: &text[s..i],
                });
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push(Token {
            start: s,
            end: text.len(),
            text: &text[s..],
        });
    }
    out
}

/// Normalized key for exact matching: lowercase words joined by single spaces.
pub fn exact_key(text: &str) -> String {
    let toks = tokenize(text);
    let mut s = String::with_capacity(text.len());
    for (i, t) in toks.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.extend(t.text.chars().flat_map(|c| c.to_lowercase()).map(|c| {
            if c == '’' {
                '\''
            } else {
                c
            }
        }));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_with_offsets() {
        let t = tokenize("Zażółć, don't Kuber-netes 'x' k8s!");
        let words: Vec<&str> = t.iter().map(|t| t.text).collect();
        assert_eq!(words, ["Zażółć", "don't", "Kuber", "netes", "x", "k8s"]);
        assert_eq!(t[0].start, 0);
        let text = "Zażółć, don't Kuber-netes 'x' k8s!";
        for tok in &t {
            assert_eq!(&text[tok.start..tok.end], tok.text);
        }
        assert_eq!(exact_key("  Wu  pe-EN "), "wu pe en");
    }
}
