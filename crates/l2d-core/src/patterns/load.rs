//! A saved catalogue read back: loading its manifest and checking its shape, counts,
//! version and digests, its resident size, and streaming its membership rows in order
//! within the budget.

use crate::resource::{ResourceGuard, busy_choice};
use crate::{L2dError, MarkedSource, MemoryBudget};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use super::{
    ALGORITHM_REVISION, FIXED, Pattern, PatternCatalogue, PatternMember, fail, finish, hash_file,
    json_hash,
};

impl PatternCatalogue {
    pub fn load(directory: &Path, budget: &mut MemoryBudget) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("pattern catalogue load", busy_choice(), budget.usage())?;
        let result = (|| {
            let path = directory.join("manifest.json");
            let size = fs::metadata(&path).map_err(fail)?.len();
            budget.require_whole(
                size.saturating_mul(32).saturating_add(FIXED),
                "loading bounded pattern metadata",
            )?;
            let mut f = File::open(&path).map_err(fail)?.take(size + 1);
            let mut bytes = Vec::new();
            f.read_to_end(&mut bytes).map_err(fail)?;
            if bytes.len() as u64 != size {
                return Err(fail("manifest changed while reading"));
            }
            let mut c: Self = serde_json::from_slice(&bytes).map_err(fail)?;
            c.settings.validate()?;
            if c.patterns.len() > c.settings.max_patterns
                || c.patterns.iter().enumerate().any(|(i, p)| {
                    p.id != i
                        || p.representative.len() > c.settings.max_text_bytes
                        || p.boundary_example.len() > c.settings.max_text_bytes
                        || p.variable_examples.len() > 2
                        || p.differing_literals.len() > 8
                })
                || c.patterns
                    .iter()
                    .map(|p| p.counts.members)
                    .try_fold(c.ungrouped.members, |a, b| a.checked_add(b))
                    != Some(c.selected_members)
            {
                return Err(fail("invalid catalogue shape/counts"));
            }
            if c.format != 1 || c.algorithm_revision != ALGORITHM_REVISION {
                return Err(fail("unsupported catalogue version"));
            }
            let expected = std::mem::take(&mut c.revision);
            if json_hash(&c)? != expected {
                return Err(fail("catalogue revision mismatch"));
            }
            c.revision = expected;
            if hash_file(&directory.join("members.jsonl"))? != c.memberships_sha256 {
                return Err(fail("membership digest mismatch"));
            }
            Ok(c)
        })();
        finish(guard, result)
    }
    /// Resident capacity estimate, independent of any mutable manifest on disk.
    pub fn held_bytes(&self) -> u64 {
        let string = |s: &String| s.capacity() as u64;
        let strings = |v: &Vec<String>| {
            v.capacity() as u64 * size_of::<String>() as u64 + v.iter().map(string).sum::<u64>()
        };
        let source = match &self.source {
            MarkedSource::Input(s) => {
                string(&s.path)
                    + string(&s.content_sha256)
                    + s.archive_entries.as_ref().map_or(0, strings)
            }
            MarkedSource::Store(s) => string(&s.name) + string(&s.content_sha256),
        };
        size_of::<Self>() as u64
            + string(&self.algorithm_revision)
            + string(&self.selection_revision)
            + string(&self.occurrence_basis)
            + string(&self.memberships_sha256)
            + string(&self.revision)
            + self.source_data_revision.as_ref().map_or(0, string)
            + source
            + string(&self.settings.masks.revision)
            + strings(&self.settings.masks.keys)
            + self.patterns.capacity() as u64 * size_of::<Pattern>() as u64
            + self
                .patterns
                .iter()
                .map(|p| {
                    string(&p.template)
                        + string(&p.representative)
                        + string(&p.boundary_example)
                        + strings(&p.variable_examples)
                        + strings(&p.differing_literals)
                })
                .sum::<u64>()
    }
    pub fn visit_members(
        &self,
        directory: &Path,
        budget: &mut MemoryBudget,
        mut each: impl FnMut(PatternMember) -> Result<(), L2dError>,
    ) -> Result<(), L2dError> {
        let guard =
            ResourceGuard::tracked("pattern membership read", busy_choice(), budget.usage())?;
        let result = (|| {
            self.settings.validate()?;
            budget.require_whole(
                self.held_bytes()
                    .saturating_add(self.settings.max_text_bytes as u64 * 32)
                    .saturating_add(FIXED),
                "streaming pattern membership and resident catalogue",
            )?;
            if hash_file(&directory.join("manifest.json"))? != json_hash(self)? {
                return Err(fail("directory manifest differs from resident catalogue"));
            }
            let path = directory.join("members.jsonl");
            if hash_file(&path)? != self.memberships_sha256 {
                return Err(fail("membership digest mismatch"));
            }
            let mut reader = BufReader::new(File::open(&path).map_err(fail)?);
            let mut count = 0;
            let mut previous = None;
            loop {
                let mut line = String::new();
                let read = reader
                    .by_ref()
                    .take(self.settings.max_text_bytes as u64 * 6 + 1024)
                    .read_line(&mut line)
                    .map_err(fail)?;
                if read == 0 {
                    break;
                }
                if !line.ends_with('\n') {
                    return Err(fail("oversized/truncated membership row"));
                }
                let row: PatternMember = serde_json::from_str(&line).map_err(fail)?;
                if row.text.len() > self.settings.max_text_bytes
                    || row.pattern.is_some_and(|i| i >= self.patterns.len())
                    || previous.as_ref().is_some_and(|p| p >= &row.member)
                {
                    return Err(fail("invalid membership identity/order"));
                }
                previous = Some(row.member.clone());
                each(row)?;
                count += 1;
            }
            if count != self.selected_members || hash_file(&path)? != self.memberships_sha256 {
                return Err(fail("membership count or digest mismatch"));
            }
            Ok(())
        })();
        finish(guard, result)
    }
}
