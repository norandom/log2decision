//! What a mark set holds: its name, label, query and source, the marked and de-selected
//! positions or ids, the selected ones, its redaction rules, and de-selecting single
//! logs.

use crate::error::L2dError;
use crate::mark_ids::{Builder as IdBuilder, WORK_BYTES as ID_WORK_BYTES};
use crate::memory::MemoryBudget;
use crate::types::Label;

use super::{
    MARKED_ID_BYTES, MarkQuery, MarkSet, MarkedInput, MarkedSource, MarkedStore, RedactionRule,
    check_redactions, not_marked,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::{FORMAT_WITH_REDACTIONS, MAX_REDACTIONS};

impl MarkSet {
    /// The name of the mark set.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The label the analyst gave the marked logs: bad or good.
    pub fn label(&self) -> Label {
        self.label
    }

    /// The query the logs were marked by.
    pub fn query(&self) -> &MarkQuery {
        &self.query
    }

    /// What the logs were marked on.
    pub fn source(&self) -> &MarkedSource {
        &self.source
    }

    /// The input the logs were marked on; `None` for a mark set of a store.
    pub fn input(&self) -> Option<&MarkedInput> {
        match &self.source {
            MarkedSource::Input(input) => Some(input),
            MarkedSource::Store(_) => None,
        }
    }

    /// The store the logs were marked on; `None` for a mark set of an input.
    pub fn store(&self) -> Option<&MarkedStore> {
        match &self.source {
            MarkedSource::Store(store) => Some(store),
            MarkedSource::Input(_) => None,
        }
    }

    /// The marked positions of an input, ascending, de-selected ones included; empty
    /// for a mark set of a store.
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }

    /// The marked ids of a store, ascending, de-selected ones included; empty for a
    /// mark set of an input.
    pub fn ids(&self, budget: &MemoryBudget) -> Result<Vec<String>, L2dError> {
        budget.require_whole(
            self.ids.len() as u64 * MARKED_ID_BYTES,
            "materializing marked IDs",
        )?;
        (0..self.ids.len())
            .map(|index| self.ids.get(index))
            .collect()
    }

    pub fn id_count(&self) -> usize {
        self.ids.len()
    }
    pub fn ids_spilled(&self) -> bool {
        self.ids.spilled()
    }
    pub fn for_each_id(
        &self,
        each: impl FnMut(&str) -> Result<(), L2dError>,
    ) -> Result<(), L2dError> {
        self.ids.each(each)
    }

    /// How many logs were marked, de-selected ones included.
    pub fn count(&self) -> u64 {
        (self.positions.len() + self.ids.len()) as u64
    }

    /// The de-selected positions, ascending.
    pub fn deselected(&self) -> &[u64] {
        &self.deselected
    }

    /// The de-selected ids, ascending.
    pub fn deselected_ids(&self, budget: &MemoryBudget) -> Result<Vec<String>, L2dError> {
        budget.require_whole(
            self.deselected_ids.len() as u64 * MARKED_ID_BYTES,
            "materializing de-selected IDs",
        )?;
        (0..self.deselected_ids.len())
            .map(|index| self.deselected_ids.get(index))
            .collect()
    }

    pub fn deselected_id_count(&self) -> usize {
        self.deselected_ids.len()
    }
    pub fn is_deselected_id(&self, id: &str) -> Result<bool, L2dError> {
        self.deselected_ids.contains(id)
    }

    /// The marked positions that are not de-selected, ascending.
    pub fn selected(&self) -> impl Iterator<Item = u64> + '_ {
        self.positions
            .iter()
            .copied()
            .filter(|position| self.deselected.binary_search(position).is_err())
    }

    /// The marked ids that are not de-selected, ascending.
    pub fn selected_ids(&self) -> impl Iterator<Item = Result<String, L2dError>> + '_ {
        (0..self.ids.len()).filter_map(|index| {
            let id = match self.ids.get(index) {
                Ok(id) => id,
                Err(error) => return Some(Err(error)),
            };
            match self.deselected_ids.contains(&id) {
                Ok(true) => None,
                Ok(false) => Some(Ok(id)),
                Err(error) => Some(Err(error)),
            }
        })
    }

    /// How many marked logs are not de-selected.
    pub fn selected_count(&self) -> u64 {
        self.count() - (self.deselected.len() + self.deselected_ids.len()) as u64
    }

    /// Whether the log at `position` of the input is marked and not de-selected.
    pub fn is_selected(&self, position: u64) -> bool {
        self.positions.binary_search(&position).is_ok()
            && self.deselected.binary_search(&position).is_err()
    }

    /// Whether the stored log `id` is marked and not de-selected.
    pub fn is_selected_id(&self, id: &str) -> Result<bool, L2dError> {
        Ok(self.ids.contains(id)? && !self.deselected_ids.contains(id)?)
    }

    /// The redaction rules kept with the mark set, in order (task 1.22); empty when none
    /// were confirmed.
    pub fn redactions(&self) -> &[RedactionRule] {
        &self.redactions
    }

    /// Keeps `rules` with the mark set in place of those it had, in their order
    /// (requirement 16.5); [`MarkSet::save`] then writes them with it. A mark set saved
    /// with rules is written as format [`FORMAT_WITH_REDACTIONS`]. Saving over the file
    /// of the same marks with other rules is allowed, as for de-selections.
    ///
    /// [`L2dError::InvalidInput`] for more than [`MAX_REDACTIONS`] rules, an empty or
    /// too long fragment, or a too long placeholder; nothing changes then. That a
    /// pattern compiles is checked where the rules are applied
    /// (`l2d_baseline::redact::RedactionRules`).
    pub fn set_redactions(&mut self, rules: Vec<RedactionRule>) -> Result<(), L2dError> {
        check_redactions(&rules)?;
        self.redactions = rules;
        Ok(())
    }

    /// De-selects single marked logs of an input by their positions (requirement
    /// 16.3): they stay in the mark set and are recorded as de-selected. De-selecting
    /// one again changes nothing.
    ///
    /// [`L2dError::InvalidInput`] naming the positions that are not marked, or for a
    /// mark set of a store; nothing is de-selected then.
    pub fn deselect(&mut self, positions: &[u64]) -> Result<(), L2dError> {
        if let MarkedSource::Store(store) = &self.source {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the mark set `{}` was made on the store {} and names its logs by id, not \
                     by position; nothing was de-selected",
                    self.name, store.name
                ),
            });
        }
        let mut unmarked: Vec<u64> = positions
            .iter()
            .copied()
            .filter(|position| self.positions.binary_search(position).is_err())
            .collect();
        if !unmarked.is_empty() {
            unmarked.sort_unstable();
            unmarked.dedup();
            return Err(not_marked(&self.name, "position", &unmarked));
        }
        self.deselected.extend_from_slice(positions);
        self.deselected.sort_unstable();
        self.deselected.dedup();
        Ok(())
    }

    /// De-selects single marked logs of a store by their ids, as [`MarkSet::deselect`]
    /// does by positions. [`L2dError::InvalidInput`] naming the ids that are not
    /// marked, or for a mark set of an input; nothing is de-selected then.
    pub fn deselect_ids(&mut self, ids: &[String], budget: &MemoryBudget) -> Result<(), L2dError> {
        if let MarkedSource::Input(input) = &self.source {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the mark set `{}` was made on the input {} and names its logs by \
                     position, not by id; nothing was de-selected",
                    self.name, input.path
                ),
            });
        }
        budget.require_whole(
            ID_WORK_BYTES + 64 * 1024 + ids.len() as u64 * 8,
            "de-selecting IDs",
        )?;
        let mut unmarked = Vec::new();
        for id in ids {
            if !self.ids.contains(id)? {
                unmarked.push(id);
            }
        }
        if !unmarked.is_empty() {
            unmarked.sort_unstable();
            unmarked.dedup();
            return Err(not_marked(&self.name, "id", &unmarked));
        }
        let mut collected = IdBuilder::new(64 * 1024);
        self.deselected_ids.each(|id| collected.push(id))?;
        for id in ids {
            collected.push(id)?;
        }
        self.deselected_ids = collected.finish()?;
        Ok(())
    }
}
