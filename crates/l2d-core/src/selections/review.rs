//! What a selection holds, the checks of its source, its revision, the explicit review
//! bound to that revision, and the export of a reviewed selection as a mark set.

use crate::{
    InputSummary, L2dError, Label, MarkQuery, MarkSet, MarkStore, MarkedSource, MemoryBudget,
};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

use super::{
    Completeness, FIXED, MEMBER_BYTES, Member, ReviewAction, ReviewDecision, ReviewPreview,
    ReviewRecord, ReviewState, SearchQuery, SearchSettings, SelectionSet, check_action, check_name,
    failed, invalid, refused, source_bytes,
};

impl SelectionSet {
    pub fn members(&self) -> &[Member] {
        &self.members
    }
    pub fn query(&self) -> &SearchQuery {
        &self.query
    }
    pub fn source(&self) -> &MarkedSource {
        &self.source
    }
    pub fn settings(&self) -> SearchSettings {
        self.settings
    }
    pub fn completeness(&self) -> &Completeness {
        &self.completeness
    }
    pub fn review(&self) -> Option<&ReviewRecord> {
        self.review.as_ref()
    }
    pub fn held_bytes(&self) -> u64 {
        FIXED
            + self.members.capacity() as u64 * MEMBER_BYTES
            + source_bytes(&self.source)
            + self.query.text().len() as u64
            + self.review.as_ref().map_or(0, |r| {
                r.decisions.capacity() as u64 * (MEMBER_BYTES + 16)
                    + r.action.analyst.len() as u64
                    + r.action.action.len() as u64
            })
    }
    pub fn require_input(
        &self,
        summary: &InputSummary,
        entries: Option<&[String]>,
    ) -> Result<(), L2dError> {
        match &self.source {
            MarkedSource::Input(s)
                if s.content_sha256 == summary.content_sha256
                    && s.archive_entries.as_deref() == entries =>
            {
                Ok(())
            }
            _ => Err(refused(
                "selection source hash or archive scope differs; search again",
            )),
        }
    }
    pub fn require_store(
        &self,
        store: &dyn MarkStore,
        budget: &mut MemoryBudget,
    ) -> Result<(), L2dError> {
        budget.require_whole(self.held_bytes(), "checking selection source")?;
        let before = budget.held_bytes();
        budget.hold(before + self.held_bytes());
        let result = store.content_sha256(budget);
        budget.hold(before);
        match (&self.source, result?) {
            (MarkedSource::Store(s), hash)
                if s.name == store.store_name() && s.content_sha256 == hash =>
            {
                Ok(())
            }
            _ => Err(refused("selection store snapshot differs; search again")),
        }
    }
    pub fn revision(&self, budget: &MemoryBudget) -> Result<String, L2dError> {
        budget.require_whole(self.held_bytes() + FIXED, "hashing selection revision")?;
        struct HashWriter(Sha256);
        impl Write for HashWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.update(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut writer = HashWriter(Sha256::new());
        serde_json::to_writer(&mut writer, self).map_err(failed)?;
        Ok(format!("{:x}", writer.0.finalize()))
    }
    pub fn preview_review(
        &self,
        decisions: &[ReviewDecision],
        budget: &MemoryBudget,
    ) -> Result<ReviewPreview, L2dError> {
        budget.require_whole(
            self.held_bytes() + FIXED + self.members.len() as u64 * (MEMBER_BYTES + 32),
            "previewing exact review members",
        )?;
        if decisions.len() > self.members.len() {
            return Err(invalid("too many review decisions"));
        }
        let mut ordered: Vec<&ReviewDecision> = decisions.iter().collect();
        ordered.sort_unstable_by(|a, b| a.member.cmp(&b.member));
        if ordered.windows(2).any(|p| p[0].member == p[1].member)
            || ordered
                .iter()
                .any(|d| self.members.binary_search(&d.member).is_err())
        {
            return Err(invalid(
                "review decisions must name unique selection members",
            ));
        }
        let decisions = self
            .members
            .iter()
            .map(|m| ReviewDecision {
                member: m.clone(),
                state: ordered
                    .binary_search_by(|d| d.member.cmp(m))
                    .map_or(ReviewState::Unresolved, |i| ordered[i].state),
            })
            .collect();
        Ok(ReviewPreview {
            revision: self.revision(budget)?,
            decisions,
        })
    }
    pub fn review_input(
        &mut self,
        preview: ReviewPreview,
        action: ReviewAction,
        summary: &InputSummary,
        entries: Option<&[String]>,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        self.require_input(summary, entries)?;
        self.apply_review(preview, action, budget)
    }
    pub fn review_store(
        &mut self,
        preview: ReviewPreview,
        action: ReviewAction,
        store: &dyn MarkStore,
        budget: &mut MemoryBudget,
    ) -> Result<(), L2dError> {
        let preview_bytes = preview.decisions.capacity() as u64 * (MEMBER_BYTES + 16)
            + action.action.len() as u64
            + action.analyst.len() as u64
            + FIXED;
        budget.require_whole(
            preview_bytes + self.held_bytes(),
            "checking reviewed store snapshot with preview held",
        )?;
        let before = budget.held_bytes();
        budget.hold(before + preview_bytes);
        let checked = self.require_store(store, budget);
        budget.hold(before);
        checked?;
        self.apply_review(preview, action, budget)
    }
    pub(crate) fn apply_review(
        &mut self,
        preview: ReviewPreview,
        action: ReviewAction,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        check_action(&action)?;
        budget.require_whole(
            self.held_bytes()
                + FIXED
                + preview.decisions.len() as u64 * (MEMBER_BYTES + 16)
                + action.action.len() as u64
                + action.analyst.len() as u64,
            "recording explicit review",
        )?;
        if preview.revision != self.revision(budget)? {
            return Err(refused(
                "review preview is stale; preview this selection revision again",
            ));
        }
        self.review = Some(ReviewRecord {
            selection_revision: preview.revision,
            action,
            decisions: preview.decisions,
        });
        Ok(())
    }
    /// Format 3 export carries exact reviewed members and revision references.
    /// `count()` includes unresolved/conflicting members as de-selected exclusions;
    /// `selected_count()` is only the requested resolved label. This prevents the
    /// existing one-MarkSet fitter from assuming excluded members are background.
    /// Persist this reviewed SelectionSet as the detailed action/decision receipt.
    pub fn export_mark_set(
        &self,
        name: &str,
        label: Label,
        budget: &MemoryBudget,
    ) -> Result<MarkSet, L2dError> {
        check_name(name)?;
        let state = match label {
            Label::Good => ReviewState::Good,
            Label::Bad => ReviewState::Bad,
            _ => return Err(invalid("export label must be good or bad")),
        };
        let review = self.review.as_ref().ok_or_else(|| {
            refused("preview and explicitly review selection before label export")
        })?;
        budget.require_whole(
            self.held_bytes()
                + FIXED
                + self.members.len() as u64 * MEMBER_BYTES * 6
                + crate::mark_ids::WORK_BYTES * 2
                + source_bytes(&self.source),
            "exporting reviewed exact members",
        )?;
        // Downstream MarkSet consumers account the actual member lengths, so do
        // not retain spare capacity or an unused vector for the other source kind.
        let excluded_count = review
            .decisions
            .iter()
            .filter(|d| matches!(d.state, ReviewState::Unresolved | ReviewState::Conflict))
            .count();
        let included_count =
            excluded_count + review.decisions.iter().filter(|d| d.state == state).count();
        let input = matches!(self.source, MarkedSource::Input(_));
        let mut positions = Vec::with_capacity(if input { included_count } else { 0 });
        let mut ids = Vec::with_capacity(if input { 0 } else { included_count });
        let mut excluded_positions = Vec::with_capacity(if input { excluded_count } else { 0 });
        let mut excluded_ids = Vec::with_capacity(if input { 0 } else { excluded_count });
        for d in &review.decisions {
            let excluded = matches!(d.state, ReviewState::Unresolved | ReviewState::Conflict);
            if d.state == state || excluded {
                match &d.member {
                    Member::Position(p) => {
                        positions.push(*p);
                        if excluded {
                            excluded_positions.push(*p);
                        }
                    }
                    Member::StoreId(id) => {
                        ids.push(id.clone());
                        if excluded {
                            excluded_ids.push(id.clone());
                        }
                    }
                }
            }
        }
        let mut marks = MarkSet::from_reviewed_selection(
            name,
            label,
            MarkQuery::ReviewedSelection {
                selection_revision: review.selection_revision.clone(),
                review_revision: self.revision(budget)?,
            },
            self.source.clone(),
            positions,
            ids,
        )?;
        if matches!(self.source, MarkedSource::Input(_)) {
            marks.deselect(&excluded_positions)?;
        } else {
            marks.deselect_ids(&excluded_ids, budget)?;
        }
        Ok(marks)
    }
}
