//! A filter compiled for the search: case folded as "ignoring case" means it, the
//! pieces of a phrase that the text index may be given, the methods of the compiled
//! filter (`Compiled`: made from a filter, its statement and parameters, and the
//! comparison done here), and what a search holds of the budget (`Share`).

use l2d_core::Label;
use rusqlite::types::ToSql;

use crate::{MAX_TEXT_BYTES, StoreError};

use super::{Compiled, Filter, INDEX_PIECE_CHARS, MAX_INDEX_PIECES};

/// The lower-case form of a character as "ignoring case" means it (see the module
/// description): its Unicode lower-case mapping when that is one character, the
/// character itself otherwise.
pub fn fold_char(character: char) -> char {
    let mut lower = character.to_lowercase();
    match (lower.next(), lower.next()) {
        (Some(one), None) => one,
        _ => character,
    }
}

/// `text` with every character in its lower-case form ([`fold_char`]).
///
/// The copy is allocated once, at exactly its length (counted in a first pass), and
/// never grows. It has at most twice the bytes of `text`: an ASCII character stays one
/// byte, and any other character has two bytes or more and its lower-case form four
/// at most. (Today the most is one and a half times: `Ⱥ`, U+023A, two bytes, becomes
/// U+2C65, three.)
pub fn fold(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let bytes: usize = text
        .chars()
        .map(|character| fold_char(character).len_utf8())
        .sum();
    let mut lower = String::with_capacity(bytes);
    for character in text.chars() {
        lower.push(fold_char(character));
    }
    lower
}

/// Whether the text index is known to fold `character` as [`fold_char`] does, for
/// every character with the same lower-case form: only such characters are given to
/// the index for a phrase that ignores case.
///
/// Two kinds of character qualify:
///
/// - a character without case, that is one the standard library maps to itself in
///   both directions: only the character itself has its lower-case form, so a text
///   that matches holds that very character, whatever the index does with it;
/// - a letter of the blocks whose case pairs are old and complete: Basic Latin,
///   Latin-1 Supplement and Latin Extended-A (below U+0180), the Greek letters U+0386
///   to U+03CE, and the Cyrillic letters U+0400 to U+045F.
///
/// Other cased letters are left out. The index's table was made for an older version
/// of Unicode than the standard library's and lacks the case pairs added since: whole
/// scripts (Cherokee, Georgian Mtavruli, Osage, Adlam) and single letters inside old
/// blocks (`ƛ`, ten IPA letters such as `ɡ` and `ɪ`, `Ϳ`, Cyrillic U+0528 to U+052F).
/// `the_text_index_never_narrows_what_ignoring_case_accepts` in `tests/search/text_index.rs`
/// checks every character of Unicode that has a case partner against the index.
pub fn index_folds_alike(character: char) -> bool {
    fn itself(mut mapped: impl Iterator<Item = char>, character: char) -> bool {
        mapped.next() == Some(character) && mapped.next().is_none()
    }
    let caseless =
        itself(character.to_lowercase(), character) && itself(character.to_uppercase(), character);
    caseless
        || character < '\u{0180}'
        || ('\u{0386}'..='\u{03CE}').contains(&character)
        || ('\u{0400}'..='\u{045F}').contains(&character)
}

/// A piece as a string of the query language of the text index.
fn quoted(piece: &str) -> String {
    let mut quoted = String::with_capacity(piece.len() + 2);
    quoted.push('"');
    for character in piece.chars() {
        if character == '"' {
            quoted.push('"');
        }
        quoted.push(character);
    }
    quoted.push('"');
    quoted
}

/// The pieces of `phrase` the text index may be given, the most useful first: its
/// first [`INDEX_PIECE_CHARS`] characters, its last, the ones in its middle. With
/// `any_character` unset, only pieces of characters the index folds as the comparison
/// does ([`index_folds_alike`]). Empty for a phrase of fewer than three characters or
/// without such a piece.
fn pieces_of(phrase: &str, any_character: bool) -> Vec<&str> {
    let characters = phrase.chars().count();
    if characters < 3 {
        return Vec::new();
    }
    let width = INDEX_PIECE_CHARS.min(characters);
    let centre = (characters - width) / 2;
    // One pass, without a list of the characters (a phrase may be as long as a text):
    // the byte offsets of the last `width` characters, and how many usable characters
    // end at the one the pass is at. A piece is its first character's number and its
    // bytes.
    let mut starts = [0usize; INDEX_PIECE_CHARS];
    let mut run = 0usize;
    let mut first: Option<(usize, &str)> = None;
    let mut last: Option<(usize, &str)> = None;
    let mut middle: Option<(usize, &str)> = None;
    for (number, (at, character)) in phrase.char_indices().enumerate() {
        starts[number % width] = at;
        run = if any_character || index_folds_alike(character) {
            run + 1
        } else {
            0
        };
        if run < width {
            continue;
        }
        let begins = number + 1 - width;
        let piece = (
            begins,
            &phrase[starts[begins % width]..at + character.len_utf8()],
        );
        first = first.or(Some(piece));
        last = Some(piece);
        if middle.is_none_or(|(other, _)| begins.abs_diff(centre) < other.abs_diff(centre)) {
            middle = Some(piece);
        }
    }
    let mut chosen: Vec<(usize, &str)> = Vec::new();
    for piece in [first, last, middle].into_iter().flatten() {
        if !chosen.iter().any(|(begins, _)| *begins == piece.0) {
            chosen.push(piece);
        }
    }
    chosen.into_iter().map(|(_, piece)| piece).collect()
}

impl<'a> Compiled<'a> {
    pub(crate) fn new(filter: &'a Filter) -> Result<Self, StoreError> {
        let mut compiled = Self {
            nothing: false,
            match_query: None,
            pieces: Vec::new(),
            label: filter.label.map(Label::as_str),
            source: filter.source.clone(),
            exact: Vec::new(),
            folded: Vec::new(),
            equals: None,
            scanned: Vec::new(),
        };
        let impossible =
            |phrase: &str| phrase.contains('\0') || phrase.len() as u64 > MAX_TEXT_BYTES;
        // The pieces each phrase offers the index, most useful first.
        let mut offered: Vec<(&'a str, Vec<&'a str>)> = Vec::new();
        for phrase in &filter.contains {
            if phrase.is_empty() {
                return Err(StoreError::InvalidQuery {
                    detail: "a phrase to search for is empty; every text contains the empty \
                             phrase, so leave it out"
                        .to_string(),
                });
            }
            if impossible(phrase) {
                compiled.nothing = true;
            } else if filter.case_exact {
                compiled.exact.push(phrase);
                offered.push((phrase, pieces_of(phrase, true)));
            } else {
                compiled.folded.push(fold(phrase));
                offered.push((phrase, pieces_of(phrase, false)));
            }
        }
        if let Some(text) = &filter.equals {
            if impossible(text) {
                compiled.nothing = true;
            } else {
                compiled.equals = Some(text);
                offered.push((text, pieces_of(text, true)));
            }
        }

        // The first piece of every phrase, then the second of every phrase, and so on.
        // A piece whose lower-case form was given already (by this phrase or another)
        // would narrow nothing and cost a slot and memory: the phrase offers its next.
        let mut given = vec![false; offered.len()];
        let mut next = vec![0usize; offered.len()];
        let mut seen: Vec<String> = Vec::new();
        for _ in 0..3 {
            for (index, (_, pieces)) in offered.iter().enumerate() {
                while let Some(piece) = pieces.get(next[index]) {
                    next[index] += 1;
                    let lower = fold(piece);
                    if seen.contains(&lower) {
                        // The index narrows for this phrase through that piece.
                        given[index] = true;
                        continue;
                    }
                    if compiled.pieces.len() < MAX_INDEX_PIECES {
                        compiled.pieces.push((*piece).to_string());
                        seen.push(lower);
                        given[index] = true;
                    }
                    break;
                }
            }
        }
        for ((phrase, _), given) in offered.iter().zip(given) {
            if !given {
                compiled.scanned.push(phrase);
            }
        }
        if !compiled.pieces.is_empty() {
            let terms: Vec<String> = compiled.pieces.iter().map(|piece| quoted(piece)).collect();
            compiled.match_query = Some(terms.join(" AND "));
        }
        Ok(compiled)
    }

    /// Whether the search reads the texts to compare them: with any phrase or an exact
    /// text.
    pub(crate) fn reads_text(&self) -> bool {
        !self.exact.is_empty() || !self.folded.is_empty() || self.equals.is_some()
    }

    /// The statement that yields `columns` of the logs that the text index, the label
    /// and the source leave, in the order they were stored. Its parameters are
    /// [`Compiled::parameters`].
    ///
    /// With the text index, the index leads (`CROSS JOIN` keeps SQLite from turning the
    /// join round) and yields its rows in the order of their row ids, which is the
    /// order of storing; without it, the rows of a label or a source come out of the
    /// SQL index in that order too. So no statement sorts, and none keeps more than the
    /// row it is at.
    pub(crate) fn sql(&self, columns: &str) -> String {
        let mut sql = format!("SELECT {columns} FROM ");
        let mut conditions = Vec::new();
        if self.match_query.is_some() {
            sql.push_str("logs_fts CROSS JOIN logs ON logs.seq = logs_fts.rowid");
            conditions.push("logs_fts MATCH ?");
        } else {
            sql.push_str("logs");
        }
        if self.label.is_some() {
            conditions.push("logs.label = ?");
        }
        if self.source.is_some() {
            conditions.push("logs.source = ?");
        }
        if !conditions.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&conditions.join(" AND "));
        }
        sql.push_str(if self.match_query.is_some() {
            " ORDER BY logs_fts.rowid"
        } else {
            " ORDER BY logs.seq"
        });
        sql
    }

    /// The values of the parameters of [`Compiled::sql`], in order.
    pub(crate) fn parameters(&self) -> Vec<&dyn ToSql> {
        let mut parameters: Vec<&dyn ToSql> = Vec::new();
        if let Some(query) = &self.match_query {
            parameters.push(query);
        }
        if let Some(label) = &self.label {
            parameters.push(label);
        }
        if let Some(source) = &self.source {
            parameters.push(source);
        }
        parameters
    }

    /// Whether `text` holds every phrase and is the exact text, where those are asked.
    fn holds(&self, text: &str) -> bool {
        self.equals.is_none_or(|wanted| wanted == text)
            && self.exact.iter().all(|phrase| text.contains(phrase))
            && (self.folded.is_empty() || {
                let lower = fold(text);
                self.folded
                    .iter()
                    .all(|phrase| lower.contains(phrase.as_str()))
            })
    }

    /// Whether the row the statement is at passes the comparison done here. `bytes` is
    /// the column with the length of the text and `text` the column with the text,
    /// which is read only when it has to be compared (and not when its length already
    /// rules the exact text out).
    pub(crate) fn accepts(
        &self,
        row: &rusqlite::Row<'_>,
        bytes: usize,
        text: usize,
    ) -> rusqlite::Result<bool> {
        if !self.reads_text() {
            return Ok(true);
        }
        if let Some(wanted) = self.equals {
            let length: u64 = row.get(bytes)?;
            if wanted.len() as u64 != length {
                return Ok(false);
            }
        }
        Ok(self.holds(row.get_ref(text)?.as_str()?))
    }
}

/// What a search holds of the budget, and what for.
pub(crate) struct Share {
    pub bytes: u64,
    /// The parts of `bytes`, for a refusal.
    pub parts: String,
    /// The longest stored text, if the share depends on it.
    pub longest_text_bytes: u64,
}
