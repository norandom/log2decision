//! Unlabelled bounded discovery selections, with explicit review receipts.
//! Existing objects/frames belong in the caller's budget; all new buffers are
//! reserved before allocation. A member cap refuses overflow, never truncates.

// Declared in the order the blocks of `impl SelectionSet` had when they were one, which
// rustdoc lists them in; the blank lines keep rustfmt from sorting them.
mod search;

mod review;

mod file;

use crate::resource::ResourceGuard;
use crate::{
    InputSummary, L2dError, LogsFrame, MarkStore, MarkedInput, MarkedSource, MemoryBudget,
};
use serde::{Deserialize, Serialize};
const FIXED: u64 = 64 * 1024;
const MEMBER_BYTES: u64 = 128;
const SAVE_BUFFER: u64 = 64 * 1024;

/// Literal/regex search anywhere; glob matches the whole record with Unicode
/// characters and backslash escapes. FTS5Trigram is the store's intrinsically
/// insensitive SQLite expression language, not word tokens or substring search.
/// Unquoted prefix expansion (`*`) is explicitly refused because its native
/// readers cannot be bounded by expression length; quoted literal stars work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SearchQuery {
    Literal { text: String, insensitive: bool },
    Glob { pattern: String, insensitive: bool },
    Regex { pattern: String, insensitive: bool },
    Fts5Trigram { expression: String },
}
impl SearchQuery {
    pub fn literal(text: impl Into<String>) -> Self {
        Self::Literal {
            text: text.into(),
            insensitive: false,
        }
    }
    pub fn glob(pattern: impl Into<String>) -> Self {
        Self::Glob {
            pattern: pattern.into(),
            insensitive: false,
        }
    }
    pub fn regex(pattern: impl Into<String>) -> Self {
        Self::Regex {
            pattern: pattern.into(),
            insensitive: false,
        }
    }
    fn text(&self) -> &str {
        match self {
            Self::Literal { text, .. } => text,
            Self::Glob { pattern, .. } | Self::Regex { pattern, .. } => pattern,
            Self::Fts5Trigram { expression } => expression,
        }
    }
    fn check(&self) -> Result<(), L2dError> {
        let maximum = if matches!(self, Self::Fts5Trigram { .. }) {
            4096
        } else {
            crate::marks::MAX_PATTERN_BYTES
        };
        if self.text().is_empty() || self.text().len() > maximum {
            return Err(invalid(
                "search text must have 1 to 65536 bytes (FTS5: at most 4096)",
            ));
        }
        Ok(())
    }
}
fn invalid(s: &str) -> L2dError {
    L2dError::InvalidInput { detail: s.into() }
}
fn refused(s: &str) -> L2dError {
    L2dError::Refused { reason: s.into() }
}
fn failed(e: impl std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!("selection: {e}"),
    }
}
/// Compile a selection with the same matching rules and resource limits as discovery.
pub fn compile(query: &SearchQuery, budget: &MemoryBudget) -> Result<regex::Regex, L2dError> {
    query.check()?;
    budget.require_whole(
        crate::marks::REGEX_HELD_BYTES + 16 * query.text().len() as u64,
        "compiling selection query",
    )?;
    let (pattern, insensitive) = match query {
        SearchQuery::Literal { text, insensitive } => (regex::escape(text), *insensitive),
        SearchQuery::Regex {
            pattern,
            insensitive,
        } => (pattern.clone(), *insensitive),
        SearchQuery::Glob {
            pattern,
            insensitive,
        } => {
            let mut out = String::with_capacity(pattern.len() * 4 + 16);
            out.push_str(r"\A(?s:");
            let mut chars = pattern.chars();
            while let Some(ch) = chars.next() {
                match ch {
                    '*' => out.push_str(".*"),
                    '?' => out.push('.'),
                    '\\' => {
                        let escaped = chars
                            .next()
                            .ok_or_else(|| invalid("content glob ends with an escape"))?;
                        out.push_str(&regex::escape(escaped.encode_utf8(&mut [0; 4])));
                    }
                    other => out.push_str(&regex::escape(other.encode_utf8(&mut [0; 4]))),
                }
            }
            out.push_str(r")\z");
            (out, *insensitive)
        }
        SearchQuery::Fts5Trigram { .. } => {
            return Err(invalid("FTS5 trigram search requires a store"));
        }
    };
    regex::RegexBuilder::new(&pattern)
        .case_insensitive(insensitive)
        .size_limit(crate::marks::REGEX_SIZE_LIMIT)
        .dfa_size_limit(crate::marks::REGEX_DFA_SIZE_LIMIT)
        .build()
        .map_err(|e| invalid(&format!("invalid selection query: {e}")))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchSettings {
    pub max_members: u64,
}
impl Default for SearchSettings {
    fn default() -> Self {
        Self {
            max_members: 100_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Member {
    Position(u64),
    StoreId(String),
}
/// Counts refer to the selected source scope. Skipped records and unsupported
/// archive entries make completeness false; entry-filter exclusions are outside scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completeness {
    pub complete: bool,
    pub records: Option<u64>,
    /// Distinct source members scanned: distinct texts for input files/archives,
    /// distinct log IDs for stores. Store IDs include source, so repeated text from
    /// two sources counts twice here. This is not independent support or a store
    /// distinct-text count; catalogues must deduplicate text separately.
    pub distinct_scanned: u64,
    pub matched: u64,
    pub skipped_records: u64,
    pub omitted_entries: u64,
}
/// Returns total stored rows, streaming matching IDs under the budget.
pub trait SelectionStore: MarkStore {
    fn fts5_trigram_ids(
        &self,
        expression: &str,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&str) -> Result<(), L2dError>,
    ) -> Result<u64, L2dError>;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewState {
    Good,
    Bad,
    Unresolved,
    Conflict,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewDecision {
    pub member: Member,
    pub state: ReviewState,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewAction {
    pub analyst: String,
    pub action: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewRecord {
    pub selection_revision: String,
    pub action: ReviewAction,
    pub decisions: Vec<ReviewDecision>,
}
/// Only preview_review constructs this revision-bound list. Unspecified members
/// are explicitly unresolved; applying it requires a fresh source check.
#[derive(Debug)]
pub struct ReviewPreview {
    revision: String,
    decisions: Vec<ReviewDecision>,
}
impl ReviewPreview {
    pub fn affected(&self) -> usize {
        self.decisions.len()
    }
    pub fn decisions(&self) -> &[ReviewDecision] {
        &self.decisions
    }
    pub fn selection_revision(&self) -> &str {
        &self.revision
    }
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionSet {
    format: u32,
    kind: String,
    name: String,
    query: SearchQuery,
    settings: SearchSettings,
    source: MarkedSource,
    completeness: Completeness,
    members: Vec<Member>,
    review: Option<ReviewRecord>,
}
fn source_bytes(source: &MarkedSource) -> u64 {
    match source {
        MarkedSource::Input(s) => {
            s.path.len() as u64
                + s.content_sha256.len() as u64
                + s.archive_entries
                    .as_ref()
                    .map_or(0, |e| e.iter().map(|s| s.len() as u64 + 32).sum())
        }
        MarkedSource::Store(s) => s.name.len() as u64 + s.content_sha256.len() as u64,
    }
}
fn input_bytes(summary: &InputSummary, entries: Option<&[String]>) -> u64 {
    summary.source_path.as_os_str().len() as u64 * 4
        + summary.content_sha256.len() as u64
        + entries.map_or(0, |e| e.iter().map(|s| s.len() as u64 + 32).sum())
}
fn input_source(
    summary: &InputSummary,
    logs: &LogsFrame,
    budget: &MemoryBudget,
) -> Result<MarkedSource, L2dError> {
    Ok(MarkedSource::Input(MarkedInput {
        path: MarkedInput::source_location(&summary.source_path)?,
        content_sha256: summary.content_sha256.clone(),
        archive_entries: None,
        interpretation: Some(crate::marks::InputInterpretation::file(logs, budget)?),
    }))
}
fn check_name(name: &str) -> Result<(), L2dError> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(invalid(
            "selection name must be 1 to 64 ASCII letters, digits, '-' or '_'",
        ));
    }
    Ok(())
}
fn hash_ok(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn check_action(a: &ReviewAction) -> Result<(), L2dError> {
    if a.analyst.trim().is_empty()
        || a.analyst.len() > 256
        || a.action.trim().is_empty()
        || a.action.len() > 4096
    {
        return Err(invalid(
            "review requires analyst (1..256 bytes) and explicit action (1..4096 bytes)",
        ));
    }
    Ok(())
}

fn finish_result<T>(guard: ResourceGuard, result: Result<T, L2dError>) -> Result<T, L2dError> {
    match result {
        Ok(value) => {
            guard.finish()?;
            Ok(value)
        }
        Err(error) => {
            drop(guard);
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemorySettings;
    #[test]
    fn search_modes_escaping_case_unicode_and_newlines() {
        let budget = MemoryBudget::observe(&MemorySettings::default()).unwrap();
        let literal = SearchQuery::Literal {
            text: "a.b".into(),
            insensitive: false,
        };
        assert!(
            compile(&literal, &budget)
                .unwrap()
                .is_match("prefix a.b suffix")
        );
        assert!(!compile(&literal, &budget).unwrap().is_match("axb"));
        let glob = SearchQuery::Glob {
            pattern: "a?b".into(),
            insensitive: false,
        };
        let matcher = compile(&glob, &budget).unwrap();
        assert!(matcher.is_match("aéb"));
        assert!(matcher.is_match("a\nb"));
        assert!(!matcher.is_match("prefix aéb"));
        assert!(!matcher.is_match("ab"));
        let escaped = SearchQuery::Glob {
            pattern: r"\*\?\\".into(),
            insensitive: false,
        };
        assert!(compile(&escaped, &budget).unwrap().is_match("*?\\"));
        let any = SearchQuery::Glob {
            pattern: "a*b".into(),
            insensitive: true,
        };
        assert!(compile(&any, &budget).unwrap().is_match("AB"));
        assert!(compile(&any, &budget).unwrap().is_match("a\n\nb"));
        let regex = SearchQuery::Regex {
            pattern: "a.b".into(),
            insensitive: false,
        };
        assert!(compile(&regex, &budget).unwrap().is_match("prefix axb"));
        assert!(
            compile(
                &SearchQuery::Glob {
                    pattern: "x\\".into(),
                    insensitive: false
                },
                &budget
            )
            .is_err()
        );
    }
}
