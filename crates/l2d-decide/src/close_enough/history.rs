//! Capturing a `MarkHistory` from a store or from an input (the marks classified,
//! conflicting originals excluded, the metadata revision hashed), and what it answers
//! afterwards: the stored groups of a logs frame, its counts and revision, the memory a
//! search over it needs, and the checks of its source, scorer and store.

use crate::exploration::ExplorationEncoder;
use l2d_baseline::BaselineScorer;
use l2d_core::patterns::PatternStore;
use l2d_core::selections::Member;
use l2d_core::{InputSummary, L2dError, Label, LogsFrame, MarkSet, MemoryBudget};
use l2d_store::{Filter, Store};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

use super::{FIXED, MarkHistory, Provenance, Row, classify, mark_bytes, refused};

impl MarkHistory {
    fn finish(
        mut rows: Vec<Row>,
        marks: &MarkSet,
        other: Option<&MarkSet>,
        snapshot: Option<String>,
        retained: u64,
    ) -> Result<Self, L2dError> {
        if other
            .is_some_and(|o| o.label() == marks.label() || !o.source().same_history(marks.source()))
        {
            return Err(refused(
                "opposite marks must have the other label and the same source",
            ));
        }
        for row in &mut rows {
            classify(marks, other, row)?;
        }
        // Resolve ambiguity globally before radius/top-k: a conflicting/de-selected
        // original cannot re-enter through a different source-qualified ID.
        let mut states: BTreeMap<&str, (Option<Label>, bool)> = BTreeMap::new();
        for row in &rows {
            let state = states.entry(&row.text).or_default();
            state.1 |= row.provenance == Provenance::Excluded
                || (state.0.is_some() && row.label.is_some() && state.0 != row.label);
            if row.label.is_some() {
                state.0 = row.label;
            }
        }
        let excluded: BTreeSet<String> = states
            .into_iter()
            .filter(|(_, (_, conflict))| *conflict)
            .map(|(text, _)| text.to_owned())
            .collect();
        for row in &mut rows {
            if excluded.contains(&row.text) {
                row.provenance = Provenance::Excluded;
                row.label = None;
            }
        }
        rows.sort_by(|a, b| a.member.cmp(&b.member));
        let mut hash = Sha256::new();
        for row in &rows {
            // Length framing and explicit None prevent ambiguous concatenation.
            let bytes = serde_json::to_vec(&(&row.member, &row.text, &row.group, row.occurrences))
                .map_err(|e| refused(e.to_string()))?;
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        let metadata_revision = format!("{:x}", hash.finalize());
        Ok(Self {
            rows,
            marks: marks.clone(),
            other: other.cloned(),
            snapshot,
            retained,
            metadata_revision,
        })
    }
    /// Read real stored groups. Re-encode originals through the chosen exploration
    /// route, so legacy stored vectors cannot silently supply a different profile.
    pub fn from_store(
        store: &Store,
        marks: &MarkSet,
        other: Option<&MarkSet>,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        let prior = budget.held_bytes();
        let result = (|| {
            let generation = store.read_generation()?;
            marks.require_store(store, budget)?;
            if let Some(o) = other {
                o.require_store(store, budget)?;
            }
            let before = store.pattern_snapshot(budget)?;
            let measured = store.matching_with(&Filter::default(), usize::MAX, budget)?;
            let retained = measured
                .read_bytes
                .saturating_mul(32)
                .saturating_add(mark_bytes(marks))
                .saturating_add(other.map_or(0, mark_bytes))
                .saturating_add(FIXED);
            budget.require_whole(
                retained,
                "bounded MarkSet history, metadata, duplicate index and output copies",
            )?;
            budget.hold(prior.saturating_add(retained));
            let frame = store.text_search_with(&Filter::default(), usize::MAX, budget)?;
            if (frame.estimated_size() as u64).saturating_mul(32) > retained {
                return Err(refused("store grew beyond admitted history bound; retry"));
            }
            let columns = || -> Result<_, l2d_core::polars::prelude::PolarsError> {
                Ok((
                    frame.column("id")?.str()?,
                    frame.column("text")?.str()?,
                    frame.column("group")?.str()?,
                    frame.column("occurrences")?.u32()?,
                ))
            };
            let (ids, texts, groups, counts) = columns().map_err(|e| refused(e.to_string()))?;
            let mut rows = Vec::with_capacity(frame.height());
            for i in 0..frame.height() {
                rows.push(Row {
                    member: Member::StoreId(ids.get(i).unwrap().into()),
                    text: texts.get(i).unwrap().into(),
                    group: groups.get(i).map(str::to_owned),
                    occurrences: u64::from(counts.get(i).unwrap()),
                    label: None,
                    provenance: Provenance::AssumedBackground,
                });
            }
            drop(frame);
            if before != store.pattern_snapshot(budget)? || generation != store.read_generation()? {
                return Err(refused("store changed while loading MarkSet history"));
            }
            marks.require_store(store, budget)?;
            Self::finish(rows, marks, other, Some(before), retained)
        })();
        if result.is_err() {
            budget.hold(prior);
        }
        result
    }
    /// Input adapters supply original text and genuine group keys; unknown stays null.
    pub fn from_input(
        logs: &LogsFrame,
        summary: &InputSummary,
        marks: &MarkSet,
        other: Option<&MarkSet>,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        Self::from_input_selection(logs, summary, None, marks, other, budget)
    }

    /// Capture original rows from a freshly read file or an exact archive entry selection.
    pub fn from_input_selection(
        logs: &LogsFrame,
        summary: &InputSummary,
        archive: Option<&l2d_core::ZipInputSettings>,
        marks: &MarkSet,
        other: Option<&MarkSet>,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        match archive {
            Some(settings) => marks.require_archive(summary, settings)?,
            None => marks.require_file(summary, logs, budget)?,
        }
        if other.is_some_and(|o| !o.source().same_history(marks.source())) {
            return Err(refused("opposite marks must bind the same input history"));
        }
        let retained = (logs.frame().estimated_size() as u64)
            .saturating_mul(32)
            .saturating_add(mark_bytes(marks))
            .saturating_add(other.map_or(0, mark_bytes))
            .saturating_add(FIXED);
        budget.require_whole(retained, "bounded input MarkSet history and output copies")?;
        let prior = budget.held_bytes();
        budget.hold(prior.saturating_add(retained));
        let rows = logs
            .records()
            .map(|r| Row {
                member: Member::Position(r.first_position),
                text: r.text,
                group: r.group,
                occurrences: u64::from(r.occurrences),
                label: None,
                provenance: Provenance::AssumedBackground,
            })
            .collect();
        let result = Self::finish(rows, marks, other, None, retained);
        if result.is_err() {
            budget.hold(prior);
        }
        result
    }
    /// Supply real stored endpoint keys to a grouped score report. Duplicate originals
    /// with conflicting or unknown keys have no unambiguous holdout group.
    pub fn stored_groups(
        &self,
        logs: &LogsFrame,
        budget: &mut MemoryBudget,
    ) -> Result<LogsFrame, L2dError> {
        use l2d_core::polars::prelude::{Column, IntoColumn, StringChunkedBuilder};
        if self.snapshot.is_none() {
            return Err(refused("stored group lookup requires a store history"));
        }
        let group_bytes = self.rows.iter().fold(0u64, |sum, r| {
            sum.saturating_add(r.group.as_ref().map_or(0, |g| g.len() as u64))
        });
        let needed = (self.rows.len() as u64)
            .saturating_mul(192)
            .saturating_add(group_bytes.saturating_mul(4))
            .saturating_add((logs.len() as u64).saturating_mul(128))
            .saturating_add(65536);
        budget.require_whole(needed, "stored group index and fitted group column")?;
        let mut groups = BTreeMap::new();
        for row in &self.rows {
            let group = row.group.as_deref();
            groups
                .entry(row.text.as_str())
                .and_modify(|known| {
                    if *known != group {
                        *known = None;
                    }
                })
                .or_insert(group);
        }
        let mut frame = logs.frame().clone();
        let texts = frame
            .column(LogsFrame::TEXT)
            .and_then(Column::str)
            .map_err(|e| refused(e.to_string()))?;
        let mut keys = StringChunkedBuilder::new(LogsFrame::GROUP.into(), logs.len());
        for text in texts.into_no_null_iter() {
            let key = groups
                .get(text)
                .ok_or_else(|| refused("fitted original missing from store history"))?;
            keys.append_option(*key);
        }
        frame
            .with_column(keys.finish().into_column())
            .map_err(|e| refused(e.to_string()))?;
        let enriched = LogsFrame::new(frame)?;
        budget.hold(budget.held_bytes().saturating_add(needed));
        Ok(enriched)
    }
    pub fn retained_bytes(&self) -> u64 {
        self.retained
    }
    /// Captured original identities, text, endpoint metadata and counts.
    pub fn metadata_revision(&self) -> &str {
        &self.metadata_revision
    }
    /// Input history is an immutable frame verified against InputSummary at capture.
    pub fn require_input_snapshot(&self) -> Result<(), L2dError> {
        if self.snapshot.is_some() {
            return Err(refused("store history requires a live store source"));
        }
        Ok(())
    }
    pub fn excluded_members(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.provenance == Provenance::Excluded)
            .count()
    }
    pub(super) fn workspace(&self, text: &str, encoder: &dyn ExplorationEncoder) -> u64 {
        let longest = self
            .rows
            .iter()
            .map(|r| r.text.len())
            .max()
            .unwrap_or(0)
            .max(text.len()) as u64;
        self.retained
            .saturating_mul(2)
            .saturating_add(longest.saturating_mul(256))
            .saturating_add(encoder.scratch_bytes())
            .saturating_add(FIXED)
    }
    pub(crate) fn require_scorer(&self, scorer: &BaselineScorer) -> Result<(), L2dError> {
        let origin = scorer
            .mark_set_origin()
            .ok_or_else(|| refused("close-enough requires an actual MarkSet scorer"))?;
        if !origin.marks().try_eq(&self.marks)? {
            return Err(refused(
                "scorer marks differ from support history; rebuild history/refit after deselection",
            ));
        }
        match (origin.other(), self.other.as_ref()) {
            (None, None) => Ok(()),
            (Some(a), Some(b)) if a.try_eq(b)? => Ok(()),
            _ => Err(refused("scorer opposite marks differ from support history")),
        }
    }
    /// Check the source immediately before consuming a batch for a mutable store.
    pub fn require_store(&self, store: &Store, budget: &mut MemoryBudget) -> Result<(), L2dError> {
        let generation = store.read_generation()?;
        self.marks.require_store(store, budget)?;
        if self.snapshot.as_deref() != Some(store.pattern_snapshot(budget)?.as_str()) {
            return Err(refused(
                "store occurrence snapshot changed; rebuild support history",
            ));
        }
        let prior = budget.held_bytes();
        let result = (|| {
            budget.require_whole(self.retained, "verify immutable history endpoint metadata")?;
            let frame = store.text_search_with(&Filter::default(), usize::MAX, budget)?;
            let check = || -> Result<bool, l2d_core::polars::prelude::PolarsError> {
                let ids = frame.column("id")?.str()?;
                let texts = frame.column("text")?.str()?;
                let groups = frame.column("group")?.str()?;
                let counts = frame.column("occurrences")?.u32()?;
                Ok(frame.height() == self.rows.len()
                    && (0..frame.height()).all(|i| {
                        let Some(id) = ids.get(i) else {
                            return false;
                        };
                        self.rows
                            .binary_search_by(|r| match &r.member {
                                Member::StoreId(saved) => saved.as_str().cmp(id),
                                _ => std::cmp::Ordering::Less,
                            })
                            .ok()
                            .is_some_and(|j| {
                                let row = &self.rows[j];
                                texts.get(i) == Some(row.text.as_str())
                                    && groups.get(i) == row.group.as_deref()
                                    && counts.get(i).map(u64::from) == Some(row.occurrences)
                            })
                    }))
            };
            if !check().map_err(|e| refused(e.to_string()))?
                || generation != store.read_generation()?
            {
                return Err(refused("store metadata changed; rebuild support history"));
            }
            Ok(())
        })();
        budget.hold(prior);
        result
    }
}
