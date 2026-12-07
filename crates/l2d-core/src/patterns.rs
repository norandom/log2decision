//! Bounded, source-bound discovery summaries. Templates are not exact matchers and
//! discovery masks never authorize fitting redactions. Membership is the authority.

// `build` sorts before `load`: rustdoc lists the blocks of `impl PatternCatalogue` in
// declaration order, and that is the order they had when they were one.
mod build;
mod grouping;
mod load;
pub mod refinement;

use crate::polars::prelude::Column;
use crate::resource::ResourceGuard;
use crate::selections::{Completeness, Member, ReviewState, SelectionSet};
use crate::{L2dError, LogsFrame, MarkStore, MarkedSource, MemoryBudget};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub use grouping::character_trigrams;

/// Store adapter with original multiplicities. Its snapshot includes counts and
/// text identity; all methods restore the incoming budget hold on errors too.
pub trait PatternStore: MarkStore {
    fn pattern_snapshot(&self, budget: &mut MemoryBudget) -> Result<String, L2dError>;
    fn pattern_batches(
        &self,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&crate::polars::prelude::DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError>;
}

const FIXED: u64 = 4 * 1024 * 1024;
const ALGORITHM_REVISION: &str = "bounded-patterns-v1";
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PatternEngine {
    DrainStyle,
    CharacterTrigram,
}
/// Key/value discovery masks only; never a RedactionRule. Exact case-sensitive key,
/// one alphanumeric value. Punctuation and all other tokens remain visible.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiscoveryMasks {
    pub revision: String,
    pub keys: Vec<String>,
}
impl Default for DiscoveryMasks {
    fn default() -> Self {
        Self {
            revision: "key-values-v1".into(),
            keys: vec!["id".into(), "user".into(), "host".into()],
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatternSettings {
    pub engine: PatternEngine,
    pub max_patterns: usize,
    pub max_text_bytes: usize,
    pub similarity_per_mille: u16,
    pub masks: DiscoveryMasks,
}
impl Default for PatternSettings {
    fn default() -> Self {
        Self {
            engine: PatternEngine::DrainStyle,
            max_patterns: 256,
            max_text_bytes: 4096,
            similarity_per_mille: 800,
            masks: DiscoveryMasks::default(),
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatternCounts {
    pub members: u64,
    /// Original input or stored occurrence count (the source count can saturate at u32::MAX).
    pub occurrences: u64,
    pub distinct_texts: u64,
    /// Distinct texts with a good/bad/conflict review; unresolved is separate.
    pub reviewed_texts: u64,
    pub reviewed_good_texts: u64,
    pub reviewed_bad_texts: u64,
    pub unresolved_texts: u64,
    pub conflicting_texts: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Pattern {
    pub id: usize,
    pub template: String,
    pub representative: String,
    pub variable_examples: Vec<String>,
    pub boundary_example: String,
    pub minimum_similarity_per_mille: u16,
    /// Differing original literal tokens are retained for inspection, not silently
    /// treated as harmless. Known outcome signatures additionally prevent merging.
    pub differing_literals: Vec<String>,
    pub possible_outcome_collision: bool,
    pub counts: PatternCounts,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatternCatalogue {
    pub format: u32,
    pub algorithm_revision: String,
    pub selection_revision: String,
    pub source: MarkedSource,
    pub source_data_revision: Option<String>,
    pub completeness: Completeness,
    pub settings: PatternSettings,
    pub occurrence_basis: String,
    pub patterns: Vec<Pattern>,
    pub ungrouped: PatternCounts,
    pub selected_members: u64,
    pub memberships_sha256: String,
    pub revision: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatternMember {
    pub member: Member,
    pub pattern: Option<usize>,
    pub text: String,
    pub occurrences: u64,
    pub review: Option<ReviewState>,
}
fn fail(e: impl std::fmt::Display) -> L2dError {
    L2dError::Refused {
        reason: format!("pattern catalogue: {e}"),
    }
}
fn checked(a: u64, b: u64) -> Result<u64, L2dError> {
    a.checked_add(b).ok_or_else(|| fail("size/count overflow"))
}
fn hash_file(path: &Path) -> Result<String, L2dError> {
    let mut f = File::open(path).map_err(fail)?;
    let mut h = Sha256::new();
    let mut bytes = [0; 65536];
    loop {
        let n = f.read(&mut bytes).map_err(fail)?;
        if n == 0 {
            break;
        }
        h.update(&bytes[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
/// SHA-256 of the streamed JSON representation, in serialization order.
pub fn json_hash<T: Serialize>(value: &T) -> Result<String, L2dError> {
    struct Hash(Sha256);
    impl Write for Hash {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.update(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut h = Hash(Sha256::new());
    serde_json::to_writer(&mut h, value).map_err(fail)?;
    Ok(format!("{:x}", h.0.finalize()))
}
fn finish<T>(guard: ResourceGuard, result: Result<T, L2dError>) -> Result<T, L2dError> {
    match result {
        Ok(x) => {
            guard.finish()?;
            Ok(x)
        }
        Err(e) => Err(e),
    }
}
impl PatternSettings {
    fn validate(&self) -> Result<(), L2dError> {
        if self.max_patterns == 0
            || self.max_patterns > 65536
            || self.max_text_bytes == 0
            || self.max_text_bytes > 1024 * 1024
            || self.similarity_per_mille == 0
            || self.similarity_per_mille > 1000
            || self.masks.keys.len() > 64
            || self.masks.revision.len() > 128
            || self
                .masks
                .keys
                .iter()
                .any(|k| k.is_empty() || k.len() > 64 || !k.chars().all(char::is_alphanumeric))
        {
            return Err(fail("invalid bounded settings"));
        }
        Ok(())
    }
    fn reservation(&self, selection: &SelectionSet) -> Result<u64, L2dError> {
        self.validate()?;
        // Includes template tokens, three full examples, signatures, trigram work sets,
        // hash indexes (including tree overhead), spool offsets, serde and write buffers.
        let groups = (self.max_patterns as u64)
            .checked_mul(self.max_text_bytes as u64 * 160 + 4096)
            .ok_or_else(|| fail("catalogue reservation overflow"))?;
        checked(
            checked(FIXED + selection.held_bytes() * 2, groups)?,
            selection.members().len() as u64 * 512 + self.max_text_bytes as u64 * 256,
        )
    }
}
struct Spool<'a> {
    selection: &'a SelectionSet,
    file: File,
    order: File,
    directory: std::path::PathBuf,
    offsets: Vec<Option<u64>>,
    max: usize,
}
impl<'a> Spool<'a> {
    fn new(selection: &'a SelectionSet, path: &Path, max: usize) -> Result<Self, L2dError> {
        Ok(Self {
            selection,
            file: File::options()
                .read(true)
                .write(true)
                .create_new(true)
                .open(path)
                .map_err(fail)?,
            order: File::options()
                .read(true)
                .write(true)
                .create_new(true)
                .open(path.with_extension("order"))
                .map_err(fail)?,
            directory: path.parent().unwrap().to_path_buf(),
            offsets: vec![None; selection.members().len()],
            max,
        })
    }
    fn add(&mut self, member: &Member, text: &str, occurrences: u64) -> Result<(), L2dError> {
        let Ok(i) = self.selection.members().binary_search(member) else {
            return Ok(());
        };
        if text.len() > self.max {
            return Err(fail(
                "selected text exceeds max_text_bytes; increase the explicit bound",
            ));
        }
        if occurrences == 0 || self.offsets[i].is_some() {
            return Err(fail("duplicate or invalid selected source identity"));
        }
        self.offsets[i] = Some(self.file.stream_position().map_err(fail)?);
        self.file
            .write_all(&occurrences.to_le_bytes())
            .map_err(fail)?;
        self.file
            .write_all(&(text.len() as u64).to_le_bytes())
            .map_err(fail)?;
        self.file.write_all(text.as_bytes()).map_err(fail)
    }
    fn frame(&mut self, logs: &LogsFrame) -> Result<(), L2dError> {
        let frame = logs.frame();
        let text = frame
            .column(LogsFrame::TEXT)
            .and_then(Column::str)
            .map_err(fail)?;
        let positions = frame
            .column(LogsFrame::FIRST_POSITION)
            .and_then(Column::u64)
            .map_err(fail)?;
        let counts = frame
            .column(LogsFrame::OCCURRENCES)
            .and_then(Column::u32)
            .map_err(fail)?;
        for ((t, p), n) in text
            .into_no_null_iter()
            .zip(positions.into_no_null_iter())
            .zip(counts.into_no_null_iter())
        {
            let member = Member::Position(p);
            self.add(&member, t, u64::from(n))?;
            let offset = self
                .selection
                .members()
                .binary_search(&member)
                .ok()
                .and_then(|i| self.offsets[i])
                .unwrap_or(u64::MAX);
            self.order.write_all(&offset.to_le_bytes()).map_err(fail)?;
        }
        Ok(())
    }
    fn read(&mut self, i: usize) -> Result<(String, u64), L2dError> {
        let pos = self.offsets[i]
            .ok_or_else(|| fail("selected member missing from source; search again"))?;
        self.file.seek(SeekFrom::Start(pos)).map_err(fail)?;
        let mut bytes = [0; 8];
        self.file.read_exact(&mut bytes).map_err(fail)?;
        let count = u64::from_le_bytes(bytes);
        self.file.read_exact(&mut bytes).map_err(fail)?;
        let len = u64::from_le_bytes(bytes);
        if len > self.max as u64 {
            return Err(fail("invalid spool length"));
        }
        let mut text = vec![0; len as usize];
        self.file.read_exact(&mut text).map_err(fail)?;
        Ok((String::from_utf8(text).map_err(fail)?, count))
    }
}
