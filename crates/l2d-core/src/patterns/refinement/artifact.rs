//! The refinement artifact: made from the whole membership of a catalogue, checked
//! against the current input or store, its resident size and reservation, the check of
//! its counts, version and revisions, and saving and loading it.

use crate::resource::{ResourceGuard, busy_choice};
use crate::selections::{Member, ReviewAction, ReviewPreview, SelectionSet};
use crate::{L2dError, MarkedSource, MemoryBudget};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use super::{PatternRefinement, Priority, publish, read};
use crate::patterns::grouping::Support;
use crate::patterns::{
    ALGORITHM_REVISION, FIXED, PatternCatalogue, PatternCounts, PatternStore, fail, finish,
    hash_file, json_hash,
};

impl PatternRefinement {
    /// Revalidate the original bytes, including the complete archive and its saved scope.
    pub fn require_current_input(&self) -> Result<(), L2dError> {
        match &self.catalogue.source {
            MarkedSource::Input(s) if hash_file(s.saved_location()?)? == s.content_sha256 => Ok(()),
            _ => Err(fail(
                "discovery input changed or is not a file/archive; search again",
            )),
        }
    }
    /// Unlike the selection ID hash, this snapshot also binds occurrence counts.
    pub fn require_current_store(
        &self,
        store: &dyn PatternStore,
        budget: &mut MemoryBudget,
    ) -> Result<(), L2dError> {
        self.reserve(budget)?;
        match &self.catalogue.source {
            MarkedSource::Store(s)
                if s.name == store.store_name()
                    && Some(store.pattern_snapshot(budget)?)
                        == self.catalogue.source_data_revision =>
            {
                Ok(())
            }
            _ => Err(fail(
                "discovery store identity/count snapshot changed; search again",
            )),
        }
    }
    pub fn review_saved_input(
        &self,
        selection: &mut SelectionSet,
        preview: ReviewPreview,
        action: ReviewAction,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        self.require_selection(selection, budget)?;
        self.require_current_input()?;
        selection.apply_review(preview, action, budget)?;
        self.require_current_input()
    }
    pub fn from_catalogue(
        c: &PatternCatalogue,
        directory: &Path,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("create pattern refinement", busy_choice(), budget.usage())?;
        let size = fs::metadata(directory.join("members.jsonl"))
            .map_err(fail)?
            .len();
        let reserve = size
            .saturating_mul(64)
            .saturating_add(c.held_bytes().saturating_mul(4))
            .saturating_add(FIXED);
        budget.require_whole(
            reserve,
            "whole bounded refinement membership (no disk refinement form)",
        )?;
        let before = budget.held_bytes();
        budget.hold(before.saturating_add(reserve));
        let result = (|| {
            let mut rows = Vec::new();
            c.visit_members(directory, budget, |row| {
                rows.push(row);
                Ok(())
            })?;
            let mut r = Self {
                format: 1,
                catalogue: c.clone(),
                catalogue_revision: c.revision.clone(),
                selection_revision: c.selection_revision.clone(),
                parent_revision: None,
                action: "initial catalogue membership".into(),
                groups: c.patterns.clone(),
                priorities: c
                    .patterns
                    .iter()
                    .map(|p| (p.id, Priority::Normal))
                    .collect(),
                ungrouped: c.ungrouped.clone(),
                rows,
                revision: String::new(),
            };
            r.check_counts()?;
            r.revision = json_hash(&r)?;
            Ok(r)
        })();
        budget.hold(before);
        finish(guard, result)
    }
    pub fn held_bytes(&self) -> u64 {
        self.catalogue
            .held_bytes()
            .saturating_mul(3)
            .saturating_add(self.rows.capacity() as u64 * 256)
            .saturating_add(
                self.rows
                    .iter()
                    .map(|r| {
                        r.text.capacity() as u64 * 4
                            + match &r.member {
                                Member::StoreId(s) => s.capacity() as u64,
                                _ => 0,
                            }
                    })
                    .sum::<u64>(),
            )
            .saturating_add(
                self.groups
                    .iter()
                    .map(|g| {
                        g.template.capacity() as u64
                            + g.representative.capacity() as u64
                            + g.boundary_example.capacity() as u64
                            + g.variable_examples
                                .iter()
                                .chain(&g.differing_literals)
                                .map(|s| s.capacity() as u64 + 32)
                                .sum::<u64>()
                            + 256
                    })
                    .sum::<u64>(),
            )
            .saturating_add(self.action.capacity() as u64 + 4096)
    }
    pub(super) fn reserve(&self, budget: &MemoryBudget) -> Result<(), L2dError> {
        budget.require_whole(
            self.held_bytes()
                .saturating_mul(12)
                .saturating_add(FIXED)
                .saturating_add(crate::marks::REGEX_HELD_BYTES),
            "refinement copies, summaries, query buffers and exact membership",
        )
    }
    fn check_counts(&self) -> Result<(), L2dError> {
        if self.rows.len() as u64 != self.catalogue.selected_members
            || self.rows.windows(2).any(|p| p[0].member >= p[1].member)
            || self.groups.windows(2).any(|p| p[0].id >= p[1].id)
            || self
                .groups
                .iter()
                .any(|g| !self.priorities.contains_key(&g.id))
            || self.priorities.len() != self.groups.len()
        {
            return Err(fail("invalid refinement membership/order/priority"));
        }
        let mut counts: BTreeMap<usize, PatternCounts> = self
            .groups
            .iter()
            .map(|p| (p.id, PatternCounts::default()))
            .collect();
        let mut ungrouped = PatternCounts::default();
        let mut support = Support::default();
        for row in &self.rows {
            if row.occurrences == 0 || row.text.len() > self.catalogue.settings.max_text_bytes {
                return Err(fail("invalid refinement text/count"));
            }
            let target = match row.pattern {
                Some(id) => counts
                    .get_mut(&id)
                    .ok_or_else(|| fail("unknown refinement group"))?,
                None => &mut ungrouped,
            };
            support.add(&row.text, row.pattern, row.review, target, row.occurrences)?;
        }
        if ungrouped != self.ungrouped
            || self
                .groups
                .iter()
                .any(|g| counts.get(&g.id) != Some(&g.counts))
        {
            return Err(fail("refinement counts differ from exact membership"));
        }
        Ok(())
    }
    pub(super) fn validate(&self, budget: &MemoryBudget) -> Result<(), L2dError> {
        self.reserve(budget)?;
        self.catalogue.settings.validate()?;
        if self.format != 1 || self.catalogue_revision != self.catalogue.revision {
            return Err(fail("unsupported refinement or catalogue identity"));
        }
        if self.catalogue.format != 1
            || self.catalogue.algorithm_revision != ALGORITHM_REVISION
            || self.catalogue.patterns.len() > self.catalogue.settings.max_patterns
            || self
                .catalogue
                .patterns
                .iter()
                .enumerate()
                .any(|(i, p)| p.id != i)
        {
            return Err(fail("invalid source catalogue contract"));
        }
        let mut c = self.catalogue.clone();
        let revision = std::mem::take(&mut c.revision);
        if json_hash(&c)? != revision {
            return Err(fail("catalogue revision mismatch"));
        }
        let mut r = self.clone();
        let revision = std::mem::take(&mut r.revision);
        if json_hash(&r)? != revision {
            return Err(fail("refinement revision mismatch"));
        }
        self.check_counts()
    }
    pub fn save(&self, path: &Path, budget: &MemoryBudget) -> Result<(), L2dError> {
        let guard =
            ResourceGuard::tracked("save pattern refinement", busy_choice(), budget.usage())?;
        let result = self.validate(budget).and_then(|_| publish(self, path));
        finish(guard, result)
    }
    pub fn load(path: &Path, budget: &MemoryBudget) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("load pattern refinement", busy_choice(), budget.usage())?;
        let result = (|| {
            let r: Self = read(path, budget)?;
            r.validate(budget)?;
            Ok(r)
        })();
        finish(guard, result)
    }
}
