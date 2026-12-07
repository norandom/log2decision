//! Searching: the reservation made before anything is allocated, and a selection
//! searched over an input frame, an archive read batch by batch, or a store.

use crate::polars::prelude::Column;
use crate::resource::{ResourceGuard, busy_choice};
use crate::{
    ArchiveSummary, InputSummary, L2dError, LogsFrame, MarkedInput, MarkedSource, MarkedStore,
    MemoryBudget, ZipInput, ZipInputSettings,
};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

use super::{
    Completeness, FIXED, MEMBER_BYTES, Member, SearchQuery, SearchSettings, SelectionSet,
    SelectionStore, check_name, compile, failed, finish_result, hash_ok, input_bytes, input_source,
    invalid, refused,
};

impl SelectionSet {
    fn reservation(
        name: &str,
        query: &SearchQuery,
        settings: SearchSettings,
        metadata: u64,
        budget: &MemoryBudget,
    ) -> Result<u64, L2dError> {
        check_name(name)?;
        query.check()?;
        if settings.max_members == 0 {
            return Err(invalid("max_members must be positive"));
        }
        let bytes = settings
            .max_members
            .checked_mul(MEMBER_BYTES)
            .and_then(|v| v.checked_add(metadata))
            .and_then(|v| {
                v.checked_add(
                    FIXED + crate::marks::REGEX_HELD_BYTES + 16 * query.text().len() as u64,
                )
            })
            .ok_or_else(|| refused("selection reservation overflow; lower max_members"))?;
        usize::try_from(settings.max_members)
            .map_err(|_| refused("max_members exceeds host capacity"))?;
        budget.require_whole(
            bytes,
            "reserving selection metadata, members and matcher before allocation",
        )?;
        Ok(bytes)
    }
    fn empty(
        name: &str,
        query: SearchQuery,
        settings: SearchSettings,
        source: MarkedSource,
    ) -> Self {
        Self {
            format: 1,
            kind: "selection-set".into(),
            name: name.into(),
            query,
            settings,
            source,
            completeness: Completeness {
                complete: true,
                records: None,
                distinct_scanned: 0,
                matched: 0,
                skipped_records: 0,
                omitted_entries: 0,
            },
            members: Vec::with_capacity(settings.max_members as usize),
            review: None,
        }
    }
    fn room(&self) -> Result<(), L2dError> {
        if self.members.len() as u64 == self.settings.max_members {
            return Err(refused(
                "selection exceeds max_members; no partial selection was returned or saved",
            ));
        }
        Ok(())
    }
    fn take(&mut self, logs: &LogsFrame, matcher: &regex::Regex) -> Result<(), L2dError> {
        let texts = logs
            .frame()
            .column(LogsFrame::TEXT)
            .and_then(Column::str)
            .map_err(failed)?;
        let positions = logs
            .frame()
            .column(LogsFrame::FIRST_POSITION)
            .and_then(Column::u64)
            .map_err(failed)?;
        for (text, position) in texts.into_no_null_iter().zip(positions.into_no_null_iter()) {
            self.completeness.distinct_scanned += 1;
            if matcher.is_match(text) {
                self.room()?;
                self.members.push(Member::Position(position));
            }
        }
        Ok(())
    }
    fn finish(&mut self) {
        self.members.sort_unstable();
        self.members.dedup();
        self.completeness.matched = self.members.len() as u64;
    }
    fn counts(&mut self, summary: &InputSummary) {
        self.completeness.records = Some(summary.records);
        self.completeness.skipped_records = summary.skipped.len() as u64;
        self.completeness.complete =
            self.completeness.skipped_records == 0 && self.completeness.omitted_entries == 0;
    }
    pub fn search_input(
        name: &str,
        query: SearchQuery,
        settings: SearchSettings,
        logs: &LogsFrame,
        summary: &InputSummary,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("selection input search", busy_choice(), budget.usage())?;
        Self::reservation(
            name,
            &query,
            settings,
            input_bytes(summary, None) * 16,
            budget,
        )?;
        if !hash_ok(&summary.content_sha256) {
            return Err(invalid("input summary has an invalid SHA-256"));
        }
        if logs.len() as u64 != summary.distinct_texts {
            return Err(invalid(
                "input frame does not cover the summary's distinct texts",
            ));
        }
        let source = input_source(summary, logs, budget)?;
        let matcher = compile(&query, budget)?;
        let mut set = Self::empty(name, query, settings, source);
        set.take(logs, &matcher)?;
        set.counts(summary);
        set.finish();
        guard.finish()?;
        Ok(set)
    }
    pub fn search_archive(
        name: &str,
        query: SearchQuery,
        settings: SearchSettings,
        path: &Path,
        options: &ZipInputSettings,
        budget: &mut MemoryBudget,
    ) -> Result<(Self, ArchiveSummary), L2dError> {
        Self::search_archive_reported(
            name,
            query,
            settings,
            path,
            options,
            budget,
            &mut |_| Ok(()),
        )
    }
    /// The unchanged archive search with a bounded caller-owned batch-plan observer.
    pub fn search_archive_reported(
        name: &str,
        query: SearchQuery,
        settings: SearchSettings,
        path: &Path,
        options: &ZipInputSettings,
        budget: &mut MemoryBudget,
        report: &mut dyn FnMut(&crate::BatchPlan) -> Result<(), L2dError>,
    ) -> Result<(Self, ArchiveSummary), L2dError> {
        let guard =
            ResourceGuard::tracked("selection archive search", busy_choice(), budget.usage())?;
        if matches!(query, SearchQuery::Fts5Trigram { .. }) {
            return Err(invalid("FTS5 trigram search requires a store"));
        }
        let metadata = path.as_os_str().len() as u64 * 4
            + options
                .entries
                .iter()
                .map(|e| e.len() as u64 + 32)
                .sum::<u64>()
            + 128;
        let reserve = Self::reservation(name, &query, settings, metadata * 16, budget)?;
        let matcher = compile(&query, budget)?;
        let before = budget.held_bytes();
        budget.hold(before + reserve);
        let result = (|| {
            let mut input = ZipInput::open(path, options, budget)?;
            input.hold_beside(before + reserve);
            let source = MarkedSource::Input(MarkedInput {
                path: MarkedInput::source_location(path)?,
                content_sha256: input.content_sha256().into(),
                archive_entries: Some(options.entries.clone()),
                interpretation: Some(crate::marks::InputInterpretation::archive(options)),
            });
            let mut set = Self::empty(name, query, settings, source);
            // Constant reservation avoids ZipBatches' hold_beside one-batch lag.
            for batch in input.batches(budget) {
                set.take(&batch?, &matcher)?;
            }
            if let Some(plan) = input.batch_plan() {
                report(plan)?;
            }
            let summary = input.finish();
            let mut file = fs::File::open(path).map_err(failed)?;
            let mut hash = Sha256::new();
            let mut buffer = [0u8; 64 * 1024];
            loop {
                let read = file.read(&mut buffer).map_err(failed)?;
                if read == 0 {
                    break;
                }
                hash.update(&buffer[..read]);
            }
            if format!("{:x}", hash.finalize()) != summary.input.content_sha256 {
                return Err(refused("archive changed during selection; search again"));
            }
            set.completeness.omitted_entries = summary
                .entries
                .iter()
                .filter(|e| {
                    e.skipped.as_ref().is_some_and(|s| {
                        !matches!(
                            s,
                            crate::EntrySkip::NoPatternMatch | crate::EntrySkip::Directory
                        )
                    })
                })
                .count() as u64;
            set.counts(&summary.input);
            set.finish();
            Ok((set, summary))
        })();
        budget.hold(before);
        finish_result(guard, result)
    }
    pub fn search_store(
        name: &str,
        query: SearchQuery,
        settings: SearchSettings,
        store: &dyn SelectionStore,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("selection store search", busy_choice(), budget.usage())?;
        let reserve = Self::reservation(
            name,
            &query,
            settings,
            store.store_name().len() as u64 + 128,
            budget,
        )?;
        let matcher = if matches!(query, SearchQuery::Fts5Trigram { .. }) {
            None
        } else {
            Some(compile(&query, budget)?)
        };
        let before = budget.held_bytes();
        budget.hold(before + reserve);
        let result = (|| {
            let hash = store.content_sha256(budget)?;
            let mut set = Self::empty(
                name,
                query,
                settings,
                MarkedSource::Store(MarkedStore {
                    name: store.store_name().into(),
                    content_sha256: hash.clone(),
                }),
            );
            if let SearchQuery::Fts5Trigram { expression } = &set.query {
                let expression = expression.clone();
                set.completeness.distinct_scanned =
                    store.fts5_trigram_ids(&expression, budget, &mut |id| {
                        set.room()?;
                        if !hash_ok(id) {
                            return Err(invalid("invalid store ID"));
                        }
                        set.members.push(Member::StoreId(id.into()));
                        Ok(())
                    })?;
            } else {
                let matcher = matcher.as_ref().expect("non-FTS matcher");
                store.text_batches(0, 0, budget, &mut |batch| {
                    let ids = batch.column("id").and_then(Column::str).map_err(failed)?;
                    let texts = batch.column("text").and_then(Column::str).map_err(failed)?;
                    for (id, text) in ids.into_no_null_iter().zip(texts.into_no_null_iter()) {
                        set.completeness.distinct_scanned += 1;
                        if matcher.is_match(text) {
                            set.room()?;
                            if !hash_ok(id) {
                                return Err(invalid("invalid store ID"));
                            }
                            set.members.push(Member::StoreId(id.into()));
                        }
                    }
                    Ok(0)
                })?;
            }
            if store.content_sha256(budget)? != hash {
                return Err(refused("store changed during selection; search again"));
            }
            set.finish();
            Ok(set)
        })();
        budget.hold(before);
        finish_result(guard, result)
    }
}
