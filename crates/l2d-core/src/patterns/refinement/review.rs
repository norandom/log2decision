//! Queries and reviews of one pattern: its proposed regular expression, the preview of
//! a query over the members of the selection and saving it, the check that a selection
//! is the one refined, and the explicit review of the pattern's members bound to this
//! revision.

use crate::resource::{ResourceGuard, busy_choice};
use crate::selections::{ReviewAction, ReviewDecision, ReviewPreview, ReviewState, SelectionSet};
use crate::{L2dError, MemoryBudget};
use std::path::Path;

use super::{PatternRefinement, QueryPreview, matcher, publish};
use crate::patterns::grouping::{masked, tokens};
use crate::patterns::{FIXED, fail, finish, json_hash};

impl PatternRefinement {
    pub fn proposed_regex(&self, id: usize, budget: &MemoryBudget) -> Result<String, L2dError> {
        let guard = ResourceGuard::tracked("propose pattern query", busy_choice(), budget.usage())?;
        self.group(id)?;
        self.reserve(budget)?;
        let mut rows = self.rows.iter().filter(|r| r.pattern == Some(id));
        let first = rows.next().ok_or_else(|| fail("empty pattern"))?;
        let literal = tokens(&first.text);
        let masked = masked(&first.text, &self.catalogue.settings.masks);
        let mut variable: Vec<bool> = literal.iter().zip(&masked).map(|(a, b)| a != b).collect();
        for row in rows {
            let other = tokens(&row.text);
            if other.len() != literal.len() {
                return Err(fail(
                    "variable token structure: provide an explicit regex to preview",
                ));
            }
            for ((slot, a), b) in variable.iter_mut().zip(&literal).zip(&other) {
                *slot |= a != b;
            }
        }
        let mut query = String::from(r"\A(?:");
        for (token, variable) in literal.iter().zip(variable) {
            if variable {
                query.push_str("(?s:.*?)");
            } else {
                query.push_str(&regex::escape(token));
            }
        }
        query.push_str(r")\z");
        finish(guard, Ok(query))
    }
    pub fn preview_query(
        &self,
        id: usize,
        query: &str,
        budget: &MemoryBudget,
    ) -> Result<QueryPreview, L2dError> {
        let guard = ResourceGuard::tracked("preview pattern query", busy_choice(), budget.usage())?;
        self.group(id)?;
        self.validate(budget)?;
        let matcher = matcher(query, budget)?;
        let mut p = QueryPreview { refinement_revision:self.revision.clone(), selection_revision:self.selection_revision.clone(), pattern:id, regex:query.into(), background_scope:"all other members of this saved selection, including ungrouped; no outside-source sample or corpus precision claim".into(), member_matches:Vec::new(), member_misses:Vec::new(), background_matches:Vec::new(), background_misses:Vec::new() };
        for row in &self.rows {
            match (row.pattern == Some(id), matcher.is_match(&row.text)) {
                (true, true) => &mut p.member_matches,
                (true, false) => &mut p.member_misses,
                (false, true) => &mut p.background_matches,
                (false, false) => &mut p.background_misses,
            }
            .push(row.member.clone());
        }
        finish(guard, Ok(p))
    }
    pub fn save_query(
        &self,
        preview: &QueryPreview,
        path: &Path,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        let guard = ResourceGuard::tracked("save pattern query", busy_choice(), budget.usage())?;
        if self.preview_query(preview.pattern, &preview.regex, budget)? != *preview {
            return Err(fail("query preview is stale or altered; preview again"));
        }
        finish(guard, publish(preview, path))
    }
    pub fn require_selection(
        &self,
        selection: &SelectionSet,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        self.validate(budget)?;
        if selection.revision(budget)? != self.selection_revision
            || selection.source() != &self.catalogue.source
            || selection.members().len() != self.rows.len()
            || selection
                .members()
                .iter()
                .zip(&self.rows)
                .any(|(m, r)| m != &r.member)
            || self.rows.iter().any(|row| {
                row.review
                    != selection.review().and_then(|review| {
                        review
                            .decisions
                            .binary_search_by(|d| d.member.cmp(&row.member))
                            .ok()
                            .map(|i| review.decisions[i].state)
                    })
            })
        {
            return Err(fail(
                "refinement selection/source/revision/membership mismatch",
            ));
        }
        Ok(())
    }
    /// The external preview names only target rows; the applied preview carries unchanged others.
    pub fn review_revision(
        &self,
        selection: &SelectionSet,
        id: usize,
        state: ReviewState,
        action: &ReviewAction,
        budget: &MemoryBudget,
    ) -> Result<String, L2dError> {
        self.group(id)?;
        self.require_selection(selection, budget)?;
        if action.analyst.trim().is_empty() || action.action.trim().is_empty() {
            return Err(fail("review needs a named analyst and action"));
        }
        budget.require_whole(
            (action.analyst.len() as u64)
                .saturating_add(action.action.len() as u64)
                .saturating_mul(4)
                .saturating_add(FIXED),
            "binding explicit review preview",
        )?;
        json_hash(&(
            "pattern-review-v1",
            &self.revision,
            &self.selection_revision,
            id,
            state,
            action,
        ))
    }
    pub fn preview_review(
        &self,
        selection: &SelectionSet,
        id: usize,
        state: ReviewState,
        budget: &MemoryBudget,
    ) -> Result<ReviewPreview, L2dError> {
        self.group(id)?;
        self.require_selection(selection, budget)?;
        budget.require_whole(
            self.held_bytes()
                .saturating_mul(4)
                .saturating_add(selection.held_bytes().saturating_mul(4))
                .saturating_add(FIXED),
            "partial review preserving all prior decisions",
        )?;
        let decisions: Vec<ReviewDecision> = self
            .rows
            .iter()
            .map(|row| ReviewDecision {
                member: row.member.clone(),
                state: if row.pattern == Some(id) {
                    state
                } else {
                    selection
                        .review()
                        .and_then(|r| {
                            r.decisions
                                .binary_search_by(|d| d.member.cmp(&row.member))
                                .ok()
                                .map(|i| r.decisions[i].state)
                        })
                        .unwrap_or(ReviewState::Unresolved)
                },
            })
            .collect();
        selection.preview_review(&decisions, budget)
    }
    pub fn with_review(
        &self,
        reviewed: &SelectionSet,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        let receipt = reviewed
            .review()
            .ok_or_else(|| fail("explicit review receipt required"))?;
        if receipt.selection_revision != self.selection_revision
            || reviewed.source() != &self.catalogue.source
            || reviewed.members().len() != self.rows.len()
            || reviewed
                .members()
                .iter()
                .zip(&self.rows)
                .any(|(m, r)| m != &r.member)
        {
            return Err(fail("review lineage/source/membership mismatch"));
        }
        let mut r = self.revised(
            format!(
                "explicit review by {}: {}",
                receipt.action.analyst, receipt.action.action
            ),
            budget,
        )?;
        for row in &mut r.rows {
            row.review = receipt
                .decisions
                .binary_search_by(|d| d.member.cmp(&row.member))
                .ok()
                .map(|i| receipt.decisions[i].state);
        }
        r.selection_revision = reviewed.revision(budget)?;
        r.summarize()?;
        Ok(r)
    }
}
