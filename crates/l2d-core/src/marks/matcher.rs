//! Matching a query: the matcher of a query, the marked positions collected in chunks
//! within the room the budget leaves, and the refusals of a query or of positions that
//! do not fit.

use polars::prelude::Column;
use regex::{Regex, RegexBuilder};

use crate::error::L2dError;
use crate::input::frame_error;
use crate::memory::{MemoryBudget, exact};
use crate::types::LogsFrame;

use super::{
    CHUNK_BYTES, CHUNK_POSITIONS, MAX_PATTERN_BYTES, MarkQuery, REGEX_DFA_SIZE_LIMIT,
    REGEX_HELD_BYTES, REGEX_SIZE_LIMIT, WANTED_POSITION_BYTES, named, shortened,
};

// --- Matching --------------------------------------------------------------------------

/// The query, ready to match.
pub(super) enum Matcher {
    Phrase(String),
    Regex(Box<Regex>),
    Positions {
        /// Sorted, without repeats.
        wanted: Vec<u64>,
        found: Vec<bool>,
    },
}

impl Matcher {
    /// Checks `query` without building anything, and returns what its matcher will
    /// hold (see the module description), so that it can be refused before it is built.
    pub(super) fn check(query: &MarkQuery) -> Result<u64, L2dError> {
        let invalid = |detail: String| Err(L2dError::InvalidInput { detail });
        match query {
            MarkQuery::ReviewedSelection { .. } => {
                invalid("reviewed selections are exact members, not replayable queries".into())
            }
            MarkQuery::Phrase { phrase } if phrase.is_empty() => {
                invalid("the phrase to mark by is empty".into())
            }
            MarkQuery::Phrase { phrase } => Ok(2 * phrase.len() as u64),
            MarkQuery::Regex { pattern } if pattern.is_empty() => {
                invalid("the regular expression to mark by is empty".into())
            }
            MarkQuery::Regex { pattern } if pattern.len() > MAX_PATTERN_BYTES => invalid(format!(
                "the regular expression to mark by has {} bytes; at most {MAX_PATTERN_BYTES} \
                 are taken",
                pattern.len()
            )),
            MarkQuery::Regex { .. } => Ok(REGEX_HELD_BYTES),
            MarkQuery::Positions { positions } if positions.is_empty() => {
                invalid("no positions to mark were given".into())
            }
            MarkQuery::Positions { positions } => {
                Ok(WANTED_POSITION_BYTES * positions.len() as u64)
            }
        }
    }

    /// The matcher of a query that passed [`Matcher::check`].
    pub(super) fn new(query: &MarkQuery) -> Result<Self, L2dError> {
        let invalid = |detail: String| Err(L2dError::InvalidInput { detail });
        match query {
            MarkQuery::ReviewedSelection { .. } => {
                invalid("reviewed selections are exact members, not replayable queries".into())
            }
            MarkQuery::Phrase { phrase } => Ok(Self::Phrase(phrase.clone())),
            MarkQuery::Regex { pattern } => RegexBuilder::new(pattern)
                .size_limit(REGEX_SIZE_LIMIT)
                .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
                .build()
                .map(|regex| Self::Regex(Box::new(regex)))
                .or_else(|error| {
                    invalid(format!(
                        "the regular expression `{}` cannot be used: {}",
                        shortened(pattern),
                        shortened(&error.to_string())
                    ))
                }),
            MarkQuery::Positions { positions } => {
                let mut wanted = positions.clone();
                wanted.sort_unstable();
                wanted.dedup();
                wanted.shrink_to_fit();
                let found = vec![false; wanted.len()];
                Ok(Self::Positions { wanted, found })
            }
        }
    }

    pub(super) fn matches(&mut self, position: u64, text: &str) -> bool {
        match self {
            Self::Phrase(phrase) => text.contains(phrase.as_str()),
            Self::Regex(regex) => regex.is_match(text),
            Self::Positions { wanted, found } => match wanted.binary_search(&position) {
                Ok(index) => {
                    found[index] = true;
                    true
                }
                Err(_) => false,
            },
        }
    }

    /// For positions: [`L2dError::InvalidInput`] naming those that named no log.
    pub(super) fn require_all_found(&self) -> Result<(), L2dError> {
        let Self::Positions { wanted, found } = self else {
            return Ok(());
        };
        let missing: Vec<u64> = wanted
            .iter()
            .zip(found)
            .filter(|(_, found)| !**found)
            .map(|(position, _)| *position)
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(L2dError::InvalidInput {
            detail: format!(
                "{} {} no log of the input: {} (a log is named by the position where its \
                 text first occurs; a repeat, a skipped record or a position beyond the \
                 input names none); nothing was marked",
                missing.len(),
                if missing.len() == 1 {
                    "position names"
                } else {
                    "positions name"
                },
                named(&missing)
            ),
        })
    }
}

// --- The marked positions --------------------------------------------------------------

/// The marked positions while they are collected, in chunks of [`CHUNK_POSITIONS`].
pub(super) struct Collected {
    chunks: Vec<Vec<u64>>,
    pub(super) len: u64,
    /// The most the chunks may take, in bytes.
    pub(super) room: u64,
}

/// What `chunks` full chunks take, with the list of them three times over (it doubles
/// as it grows, and holds the old and the new room for a moment).
fn chunk_bytes(chunks: u64) -> u64 {
    chunks * CHUNK_BYTES + 3 * size_of::<Vec<u64>>() as u64 * chunks.next_power_of_two().max(4)
}

impl Collected {
    pub(super) fn new(room: u64) -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
            room,
        }
    }

    fn held_bytes(&self) -> u64 {
        chunk_bytes(self.chunks.len() as u64)
    }

    /// Sets the room to what is held now and what `rows` more positions can take, and
    /// returns it.
    pub(super) fn reserve_for(&mut self, rows: u64) -> u64 {
        let chunks = self.chunks.len() as u64 + rows.div_ceil(CHUNK_POSITIONS as u64) + 1;
        self.room = chunk_bytes(chunks);
        self.room
    }

    /// Marks the rows of `batch` that `matcher` matches. The inner error is the room a
    /// new chunk needed when it did not fit.
    pub(super) fn take(
        &mut self,
        matcher: &mut Matcher,
        batch: &LogsFrame,
    ) -> Result<Result<(), u64>, L2dError> {
        let failed = |error| frame_error("marking the logs of a batch", &error);
        let frame = batch.frame();
        let texts = frame
            .column(LogsFrame::TEXT)
            .and_then(Column::str)
            .map_err(failed)?;
        let positions = frame
            .column(LogsFrame::FIRST_POSITION)
            .and_then(Column::u64)
            .map_err(failed)?;
        for (text, position) in texts.into_no_null_iter().zip(positions.into_no_null_iter()) {
            if matcher.matches(position, text)
                && let Err(needed) = self.push(position)
            {
                return Ok(Err(needed));
            }
        }
        Ok(Ok(()))
    }

    fn push(&mut self, position: u64) -> Result<(), u64> {
        let full = self
            .chunks
            .last()
            .is_none_or(|chunk| chunk.len() == CHUNK_POSITIONS);
        if full {
            let needed = chunk_bytes(self.chunks.len() as u64 + 1);
            if needed > self.room {
                return Err(needed);
            }
            self.chunks.push(Vec::with_capacity(CHUNK_POSITIONS));
        }
        if let Some(chunk) = self.chunks.last_mut() {
            chunk.push(position);
        }
        self.len += 1;
        Ok(())
    }

    /// The positions in one sorted list without repeats: the chunks and the list
    /// together must fit the room; otherwise the chunks back, with what was needed.
    pub(super) fn into_sorted(self) -> Result<Vec<u64>, (Self, u64)> {
        let needed = self.held_bytes() + 8 * self.len;
        if needed > self.room {
            return Err((self, needed));
        }
        let mut positions = Vec::with_capacity(self.len as usize);
        for chunk in self.chunks {
            positions.extend_from_slice(&chunk);
        }
        positions.sort_unstable();
        positions.dedup();
        Ok(positions)
    }
}

pub(super) fn query_refused(name: &str, fixed: u64, left: u64, budget: &MemoryBudget) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "marking `{name}` needs {} for its query before it marks a log, but {} is left of \
             the memory limit of {}; nothing was marked",
            exact(fixed),
            exact(left),
            exact(budget.limit_bytes())
        ),
    }
}

pub(super) fn positions_refused(
    name: &str,
    collected: &Collected,
    needed: u64,
    fixed: u64,
    left: u64,
    budget: &MemoryBudget,
) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "the marked positions of `{name}` do not fit: {} logs were marked so far, and \
             holding their positions needs {} beside {} for the query, but {} is left of the \
             memory limit of {}; nothing was saved",
            collected.len,
            exact(needed),
            exact(fixed),
            exact(left),
            exact(budget.limit_bytes())
        ),
    }
}
