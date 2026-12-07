//! Edits of a refinement, each a new revision whose parent is this one: splitting a
//! group by a regular expression, merging groups, setting the priority of a group, and
//! summarizing the groups again from the exact membership.

use crate::resource::{ResourceGuard, busy_choice};
use crate::{L2dError, MemoryBudget};
use std::collections::BTreeSet;

use super::{PatternRefinement, Priority, matcher};
use crate::patterns::grouping::{Support, similarity, tokens};
use crate::patterns::{FIXED, Pattern, PatternCounts, PatternEngine, fail, finish, json_hash};

impl PatternRefinement {
    pub(super) fn group(&self, id: usize) -> Result<&Pattern, L2dError> {
        self.groups
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| fail("unknown pattern id"))
    }
    pub(super) fn revised(&self, action: String, budget: &MemoryBudget) -> Result<Self, L2dError> {
        self.validate(budget)?;
        budget.require_whole(
            self.held_bytes()
                .saturating_mul(12)
                .saturating_add(action.len() as u64 * 4)
                .saturating_add(FIXED),
            "refinement action and lineage",
        )?;
        let mut next = self.clone();
        next.parent_revision = Some(self.revision.clone());
        next.action = action;
        next.revision.clear();
        Ok(next)
    }
    pub(super) fn summarize(&mut self) -> Result<(), L2dError> {
        let ids: BTreeSet<usize> = self.rows.iter().filter_map(|r| r.pattern).collect();
        self.groups.clear();
        self.priorities.retain(|id, _| ids.contains(id));
        for id in ids {
            let mut members = self.rows.iter().filter(|r| r.pattern == Some(id));
            let first = members.next().ok_or_else(|| fail("empty pattern"))?;
            let mut words = tokens(&first.text);
            let mut p = Pattern {
                id,
                template: first.text.clone(),
                representative: first.text.clone(),
                variable_examples: Vec::new(),
                boundary_example: first.text.clone(),
                minimum_similarity_per_mille: 1000,
                differing_literals: Vec::new(),
                possible_outcome_collision: false,
                counts: PatternCounts::default(),
            };
            let mut variable_structure = false;
            for row in members {
                if row.text != p.representative
                    && p.variable_examples.len() < 2
                    && !p.variable_examples.contains(&row.text)
                {
                    p.variable_examples.push(row.text.clone());
                }
                let other = tokens(&row.text);
                let score = similarity(
                    PatternEngine::DrainStyle,
                    &tokens(&p.representative),
                    &other,
                );
                if score < p.minimum_similarity_per_mille {
                    p.minimum_similarity_per_mille = score;
                    p.boundary_example = row.text.clone();
                }
                if words.len() != other.len() {
                    variable_structure = true;
                    p.possible_outcome_collision = true;
                }
                for (a, b) in words.iter_mut().zip(&other) {
                    if a != b {
                        p.possible_outcome_collision = true;
                        if p.differing_literals.len() < 8 {
                            p.differing_literals.push(format!("{a} -> {b}"));
                        }
                        *a = "<*>".into();
                    }
                }
            }
            p.template = if variable_structure {
                "[variable structure; inspect exact members]".into()
            } else {
                words.concat()
            };
            self.priorities.entry(id).or_insert(Priority::Normal);
            self.groups.push(p);
        }
        self.ungrouped = PatternCounts::default();
        let mut support = Support::default();
        for row in &self.rows {
            let counts = match row.pattern {
                Some(id) => {
                    &mut self
                        .groups
                        .iter_mut()
                        .find(|p| p.id == id)
                        .ok_or_else(|| fail("missing group"))?
                        .counts
                }
                None => &mut self.ungrouped,
            };
            support.add(&row.text, row.pattern, row.review, counts, row.occurrences)?;
        }
        self.revision = json_hash(self)?;
        Ok(())
    }
    pub fn split(&self, id: usize, pattern: &str, budget: &MemoryBudget) -> Result<Self, L2dError> {
        let guard = ResourceGuard::tracked("split pattern", busy_choice(), budget.usage())?;
        self.group(id)?;
        self.reserve(budget)?;
        let matcher = matcher(pattern, budget)?;
        let mut r = self.revised(format!("split pattern {id} by regex {pattern}"), budget)?;
        let next = self
            .groups
            .iter()
            .map(|p| p.id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| fail("pattern id overflow"))?;
        let mut yes = 0;
        let mut no = 0;
        for row in &mut r.rows {
            if row.pattern == Some(id) {
                if matcher.is_match(&row.text) {
                    row.pattern = Some(next);
                    yes += 1;
                } else {
                    no += 1;
                }
            }
        }
        if yes == 0 || no == 0 {
            return Err(fail("split must leave two nonempty groups"));
        }
        r.priorities.insert(next, self.priorities[&id]);
        r.summarize()?;
        finish(guard, Ok(r))
    }
    pub fn merge(&self, ids: &[usize], budget: &MemoryBudget) -> Result<Self, L2dError> {
        let guard = ResourceGuard::tracked("merge patterns", busy_choice(), budget.usage())?;
        if ids.len() < 2 || ids.len() > self.groups.len() {
            return Err(fail("merge needs at least two distinct groups"));
        }
        for (i, id) in ids.iter().enumerate() {
            self.group(*id)?;
            if ids[..i].contains(id) {
                return Err(fail("duplicate merge group"));
            }
        }
        let target = *ids.iter().min().ok_or_else(|| fail("empty merge"))?;
        let mut r = self.revised(
            format!("merge patterns {ids:?}; priority from pattern {target}"),
            budget,
        )?;
        for row in &mut r.rows {
            if row.pattern.is_some_and(|id| ids.contains(&id)) {
                row.pattern = Some(target);
            }
        }
        r.summarize()?;
        finish(guard, Ok(r))
    }
    pub fn prioritize(
        &self,
        id: usize,
        priority: Priority,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard = ResourceGuard::tracked("pattern priority", busy_choice(), budget.usage())?;
        self.group(id)?;
        let mut r = self.revised(
            format!("priority pattern {id}: {priority:?}; labels unchanged"),
            budget,
        )?;
        r.priorities.insert(id, priority);
        r.revision = json_hash(&r)?;
        finish(guard, Ok(r))
    }
}
