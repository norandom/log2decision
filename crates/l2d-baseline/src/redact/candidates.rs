//! The candidate fragments of a text: how a text is cut into tokens and paths at its
//! separators, and which of them are candidates (`candidate_fragments`).

use super::RedactionSettings;

// --- Candidates -------------------------------------------------------------------------

/// Whether `byte` ends a word.
fn is_separator(byte: u8) -> bool {
    byte <= b' '
        || byte == 0x7f
        || matches!(
            byte,
            b'"' | b'\''
                | b'('
                | b')'
                | b','
                | b';'
                | b'<'
                | b'='
                | b'>'
                | b'?'
                | b'['
                | b'\\'
                | b']'
                | b'`'
                | b'{'
                | b'|'
                | b'}'
                | b'&'
        )
}

/// Whether `byte` belongs to a token: neither a separator nor `/`.
pub(super) fn is_token_byte(byte: u8) -> bool {
    !is_separator(byte) && byte != b'/'
}

/// Whether `fragment` holds a letter, a digit or a non-ASCII byte.
fn has_content(fragment: &[u8]) -> bool {
    fragment
        .iter()
        .any(|byte| byte.is_ascii_alphanumeric() || *byte >= 0x80)
}

/// The candidates of `text` as byte ranges, sorted by their text and without repeats.
pub(super) fn cut(text: &str, settings: &RedactionSettings, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let bytes = text.as_bytes();
    // Adds `start..end` when it is a candidate; `false` once the log has all it takes.
    let take = |start: usize, end: usize, out: &mut Vec<(usize, usize)>| -> bool {
        if end - start > settings.max_fragment_bytes || !has_content(&bytes[start..end]) {
            return true;
        }
        if out.len() >= settings.max_fragments_per_log {
            return false;
        }
        out.push((start, end));
        true
    };
    let mut at = 0;
    'words: while at < bytes.len() {
        if is_separator(bytes[at]) {
            at += 1;
            continue;
        }
        let start = at;
        while at < bytes.len() && !is_separator(bytes[at]) {
            at += 1;
        }
        let end = at;
        let mut token = start;
        for slash in start..=end {
            if slash < end && bytes[slash] != b'/' {
                continue;
            }
            if slash > token && !take(token, slash, out) {
                break 'words;
            }
            if slash < end {
                let after_slash = slash > start && bytes[slash - 1] == b'/';
                let before_slash = slash + 1 < end && bytes[slash + 1] != b'/';
                if !after_slash && before_slash && !take(slash, end, out) {
                    break 'words;
                }
            }
            token = slash + 1;
        }
    }
    out.sort_unstable_by(|a, b| bytes[a.0..a.1].cmp(&bytes[b.0..b.1]));
    out.dedup_by(|a, b| bytes[a.0..a.1] == bytes[b.0..b.1]);
}

/// The candidate fragments of `text` under `settings` (module documentation, "Candidate
/// fragments"), sorted and without repeats.
pub fn candidate_fragments<'t>(text: &'t str, settings: &RedactionSettings) -> Vec<&'t str> {
    let mut ranges = Vec::new();
    cut(text, settings, &mut ranges);
    ranges
        .into_iter()
        .map(|(start, end)| &text[start..end])
        .collect()
}
