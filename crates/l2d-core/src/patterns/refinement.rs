//! Explicit, immutable analyst refinements. Membership, never templates, is authority.

// These names sort in the order the blocks of `impl PatternRefinement` had when
// they were one, which is the declaration order rustdoc lists them in.
mod artifact;
mod edit;
mod review;

use crate::selections::Member;
use crate::{L2dError, MemoryBudget};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use super::{FIXED, Pattern, PatternCatalogue, PatternCounts, PatternMember, fail};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Normal,
    Promoted,
    Hidden,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatternRefinement {
    pub format: u32,
    pub catalogue: PatternCatalogue,
    pub catalogue_revision: String,
    pub selection_revision: String,
    pub parent_revision: Option<String>,
    pub action: String,
    pub groups: Vec<Pattern>,
    pub priorities: BTreeMap<usize, Priority>,
    pub ungrouped: PatternCounts,
    pub rows: Vec<PatternMember>,
    pub revision: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct QueryPreview {
    pub refinement_revision: String,
    pub selection_revision: String,
    pub pattern: usize,
    pub regex: String,
    pub background_scope: String,
    pub member_matches: Vec<Member>,
    pub member_misses: Vec<Member>,
    pub background_matches: Vec<Member>,
    pub background_misses: Vec<Member>,
}

/// Atomic immutable publication; a collision never overwrites an existing artifact.
fn publish(value: &impl Serialize, path: &Path) -> Result<(), L2dError> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = path
        .parent()
        .ok_or_else(|| fail("output needs a parent directory"))?;
    fs::create_dir_all(parent).map_err(fail)?;
    let temp = parent.join(format!(
        ".refinement-{}-{}.saving",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(fail)?;
        serde_json::to_writer(&mut file, value).map_err(fail)?;
        file.sync_all().map_err(fail)?;
        drop(file);
        fs::hard_link(&temp, path).map_err(fail)?;
        Ok(())
    })();
    let _ = fs::remove_file(temp);
    result
}
fn read<T: serde::de::DeserializeOwned>(path: &Path, budget: &MemoryBudget) -> Result<T, L2dError> {
    let size = fs::metadata(path).map_err(fail)?.len();
    budget.require_whole(
        size.saturating_mul(64).saturating_add(FIXED),
        "loading complete bounded refinement artifact",
    )?;
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(fail)?
        .take(size.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(fail)?;
    if bytes.len() as u64 != size {
        return Err(fail("artifact changed during read"));
    }
    serde_json::from_slice(&bytes).map_err(fail)
}
impl QueryPreview {
    pub fn held_bytes(&self) -> u64 {
        let lists = [
            &self.member_matches,
            &self.member_misses,
            &self.background_matches,
            &self.background_misses,
        ];
        self.regex.capacity() as u64
            + self.background_scope.capacity() as u64
            + 512
            + lists
                .iter()
                .map(|v| {
                    v.capacity() as u64 * 64
                        + v.iter()
                            .map(|m| match m {
                                Member::StoreId(s) => s.capacity() as u64,
                                _ => 0,
                            })
                            .sum::<u64>()
                })
                .sum::<u64>()
    }
    pub fn load(path: &Path, budget: &MemoryBudget) -> Result<Self, L2dError> {
        read(path, budget)
    }
}
fn matcher(query: &str, budget: &MemoryBudget) -> Result<regex::Regex, L2dError> {
    budget.require_whole(
        crate::marks::REGEX_HELD_BYTES.saturating_add(query.len() as u64 * 32),
        "bounded refinement regex",
    )?;
    regex::RegexBuilder::new(query)
        .size_limit(crate::marks::REGEX_SIZE_LIMIT)
        .dfa_size_limit(crate::marks::REGEX_DFA_SIZE_LIMIT)
        .build()
        .map_err(|e| L2dError::InvalidInput {
            detail: format!("invalid discovery regex: {e}"),
        })
}
