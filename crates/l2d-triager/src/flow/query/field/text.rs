//! Text matching as Splunk does it: breaker classes, wildcard and `LIKE` patterns
//! matched as a whole or as terms, automatic `key=value` extraction and the `punct` of
//! a text.

/// Splunk's default major breakers (`segmenters.conf`), as single characters.
pub(in crate::flow::query) fn is_major(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '[' | ']'
                | '<'
                | '>'
                | '('
                | ')'
                | '{'
                | '}'
                | '|'
                | '!'
                | ';'
                | ','
                | '\''
                | '"'
                | '*'
                | '&'
                | '?'
                | '+'
        )
}

/// Splunk's default minor breakers.
pub(in crate::flow::query) fn is_minor(c: char) -> bool {
    matches!(
        c,
        '/' | ':' | '=' | '@' | '.' | '-' | '$' | '#' | '%' | '\\' | '_'
    )
}

fn is_breaker(c: char) -> bool {
    is_major(c) || is_minor(c)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::flow::query) enum Piece {
    Char(char),
    /// `*` in SPL, `%` in LIKE.
    Star,
    /// `_` in LIKE.
    One,
}

/// SPL wildcard text: `*` is the only wildcard; `\*` and `\\` are literal.
pub(in crate::flow::query) fn wildcard(text: &str) -> Vec<Piece> {
    let mut pieces = Vec::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' => {
                if pieces.last() != Some(&Piece::Star) {
                    pieces.push(Piece::Star);
                }
            }
            '\\' => pieces.push(Piece::Char(
                chars.next_if(|n| matches!(n, '*' | '\\')).unwrap_or('\\'),
            )),
            c => pieces.push(Piece::Char(c)),
        }
    }
    pieces
}

/// SQL LIKE text: `%` matches any run and `_` one character.
pub(in crate::flow::query) fn like(text: &str) -> Vec<Piece> {
    text.chars()
        .map(|c| match c {
            '%' => Piece::Star,
            '_' => Piece::One,
            c => Piece::Char(c),
        })
        .collect()
}

pub(in crate::flow::query) fn literal_text(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Char(c) => *c,
            Piece::Star => '*',
            Piece::One => '_',
        })
        .collect()
}

fn fold(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

fn same(a: char, b: char, insensitive: bool) -> bool {
    a == b || (insensitive && fold(a) == fold(b))
}

/// Match `pieces` from byte `t` of `text`. Stars may only consume characters
/// accepted by `star`. Succeeds at the first end position `end` accepts.
fn match_at(
    pieces: &[Piece],
    text: &str,
    mut t: usize,
    insensitive: bool,
    star: impl Fn(char) -> bool,
    end: impl Fn(usize) -> bool,
) -> bool {
    let mut p = 0;
    let mut resume: Option<(usize, usize)> = None;
    loop {
        if p == pieces.len() {
            if end(t) {
                return true;
            }
        } else {
            let next = text[t..].chars().next();
            match (pieces[p], next) {
                (Piece::Star, _) => {
                    resume = Some((p + 1, t));
                    p += 1;
                    continue;
                }
                (Piece::One, Some(c)) => {
                    p += 1;
                    t += c.len_utf8();
                    continue;
                }
                (Piece::Char(want), Some(c)) if same(want, c, insensitive) => {
                    p += 1;
                    t += c.len_utf8();
                    continue;
                }
                _ => {}
            }
        }
        // Let the most recent star consume one more character.
        let Some((after, from)) = resume else {
            return false;
        };
        let Some(c) = text[from..].chars().next() else {
            return false;
        };
        if !star(c) {
            return false;
        }
        resume = Some((after, from + c.len_utf8()));
        p = after;
        t = from + c.len_utf8();
    }
}

/// Whole-value wildcard match, as for `field=value`.
pub(in crate::flow::query) fn glob_full(pieces: &[Piece], text: &str, insensitive: bool) -> bool {
    match_at(pieces, text, 0, insensitive, |_| true, |t| t == text.len())
}

/// Splunk term semantics over `_raw`: the term must begin and end at a breaker
/// (major or minor) unless its own edge character is a breaker or a wildcard.
/// Wildcards stay inside one major segment. `TERM()` uses major breakers only.
pub(in crate::flow::query) fn term_in(
    pieces: &[Piece],
    text: &str,
    insensitive: bool,
    major_only: bool,
) -> bool {
    let boundary = |c: char| {
        if major_only {
            is_major(c)
        } else {
            is_breaker(c)
        }
    };
    let needs_left = matches!(pieces.first(), Some(Piece::Char(c)) if !boundary(*c));
    let needs_right = matches!(pieces.last(), Some(Piece::Char(c)) if !boundary(*c));
    // A leading star absorbs any start inside a major segment, so trying each
    // segment's first position is enough and keeps the scan linear in segments.
    let leading_star = pieces.first() == Some(&Piece::Star);
    let end = |t: usize| !needs_right || text[t..].chars().next().is_none_or(boundary);
    let mut previous: Option<char> = None;
    for (start, c) in text
        .char_indices()
        .chain(std::iter::once((text.len(), '\0')))
    {
        let start_ok = if leading_star {
            previous.is_none_or(is_major)
        } else {
            !needs_left || previous.is_none_or(boundary)
        };
        if start_ok && match_at(pieces, text, start, insensitive, |c| !is_major(c), end) {
            return true;
        }
        previous = Some(c);
    }
    false
}

/// Splunk-style automatic extraction (`KV_MODE = auto`): the first `key=value`
/// in `_raw` whose key is not part of a longer key. A value is a quoted string
/// or runs to whitespace, `,`, `;`, `&` or `"`.
pub(crate) fn kv_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    if key.is_empty() {
        return None;
    }
    let key_char = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '-');
    let mut from = 0;
    while let Some(found) = text[from..].find(key) {
        let start = from + found;
        let end = start + key.len();
        from = start + text[start..].chars().next().map_or(1, char::len_utf8);
        if text[..start].chars().next_back().is_some_and(key_char) {
            continue;
        }
        let Some(rest) = text[end..].strip_prefix('=') else {
            continue;
        };
        let value = match rest.strip_prefix('"') {
            Some(quoted) => quoted.find('"').map(|i| &quoted[..i]),
            None => {
                let stop = rest
                    .find(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '&' | '"'))
                    .unwrap_or(rest.len());
                Some(&rest[..stop])
            }
        };
        if let Some(value) = value.filter(|v| !v.is_empty()) {
            return Some(value);
        }
    }
    None
}

/// Heap bytes of one `punct` value: 30 characters of up to 4 bytes each.
pub(in crate::flow::query) const PUNCT_BYTES: u64 = 120;

/// Splunk's `punct`: the first 30 punctuation characters of `_raw`, with a
/// space as `_`, a tab as `t` and a line break as `n`.
pub(in crate::flow::query) fn punct(text: &str) -> String {
    let mut out = String::with_capacity(PUNCT_BYTES as usize);
    let mut count = 0;
    for c in text.chars() {
        if count == 30 {
            break;
        }
        let mapped = match c {
            ' ' => '_',
            '\t' => 't',
            '\n' => 'n',
            '\r' => 'r',
            c if c.is_alphanumeric() || c.is_whitespace() => continue,
            c => c,
        };
        out.push(mapped);
        count += 1;
    }
    out
}
