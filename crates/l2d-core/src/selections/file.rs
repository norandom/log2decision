//! The selection's file: publishing it once without replacing an existing one, loading
//! it within the budget, and validating what is saved or loaded.

use crate::resource::{ResourceGuard, busy_choice};
use crate::{L2dError, MarkedSource, MemoryBudget};
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use super::{
    FIXED, Member, SAVE_BUFFER, SearchQuery, SelectionSet, check_action, check_name, failed,
    finish_result, hash_ok, invalid, refused,
};

impl SelectionSet {
    /// Immutable artifact publication: an existing destination is never replaced.
    pub fn save(&self, path: &Path, budget: &MemoryBudget) -> Result<(), L2dError> {
        let guard = ResourceGuard::tracked("saving selection", busy_choice(), budget.usage())?;
        budget.require_whole(
            self.held_bytes() + 2 * SAVE_BUFFER,
            "saving selection manifest",
        )?;
        self.validate()?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = path
            .parent()
            .ok_or_else(|| invalid("selection output needs a parent directory"))?;
        fs::create_dir_all(parent).map_err(failed)?;
        let temporary = parent.join(format!(
            ".selection-{}-{}.saving",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let result = (|| {
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .map_err(failed)?;
            let mut out = io::BufWriter::with_capacity(SAVE_BUFFER as usize, file);
            serde_json::to_writer_pretty(&mut out, self).map_err(failed)?;
            out.flush().map_err(failed)?;
            out.get_ref().sync_all().map_err(failed)?;
            drop(out);
            fs::hard_link(&temporary, path).map_err(failed)?;
            fs::remove_file(&temporary).map_err(failed)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        finish_result(guard, result)
    }
    pub fn load(path: &Path, budget: &MemoryBudget) -> Result<Self, L2dError> {
        let guard = ResourceGuard::tracked("loading selection", busy_choice(), budget.usage())?;
        let file = fs::File::open(path).map_err(failed)?;
        let bytes = file.metadata().map_err(failed)?.len();
        let reserve = bytes
            .checked_mul(64)
            .and_then(|v| v.checked_add(FIXED))
            .ok_or_else(|| refused("selection file too large"))?;
        budget.require_whole(
            reserve,
            "loading selection metadata and members before allocation",
        )?;
        let mut input = Vec::with_capacity(
            usize::try_from(bytes).map_err(|_| refused("selection file exceeds host capacity"))?,
        );
        file.take(bytes).read_to_end(&mut input).map_err(failed)?;
        let set: Self = serde_json::from_slice(&input).map_err(failed)?;
        set.validate()?;
        guard.finish()?;
        Ok(set)
    }
    fn validate(&self) -> Result<(), L2dError> {
        check_name(&self.name)?;
        self.query.check()?;
        if self.format != 1
            || self.kind != "selection-set"
            || self.settings.max_members == 0
            || self.members.len() as u64 > self.settings.max_members
            || self.completeness.matched != self.members.len() as u64
            || self.completeness.distinct_scanned < self.completeness.matched
            || self.completeness.complete
                != (self.completeness.skipped_records == 0
                    && self.completeness.omitted_entries == 0)
            || !self.members.windows(2).all(|p| p[0] < p[1])
        {
            return Err(invalid(
                "invalid selection version, membership or completeness",
            ));
        }
        let store = matches!(self.source, MarkedSource::Store(_));
        let hash = match &self.source {
            MarkedSource::Input(s) => &s.content_sha256,
            MarkedSource::Store(s) => &s.content_sha256,
        };
        if !hash_ok(hash) || (!store && matches!(self.query, SearchQuery::Fts5Trigram { .. })) {
            return Err(invalid("invalid selection source/query"));
        }
        if self.members.iter().any(|m| match m {
            Member::Position(_) => store,
            Member::StoreId(id) => !store || !hash_ok(id),
        }) {
            return Err(invalid("invalid selection member identity"));
        }
        if let Some(r) = &self.review {
            check_action(&r.action)?;
            if !hash_ok(&r.selection_revision)
                || r.decisions.len() != self.members.len()
                || r.decisions
                    .iter()
                    .zip(&self.members)
                    .any(|(d, m)| &d.member != m)
            {
                return Err(invalid("invalid selection review provenance"));
            }
        }
        Ok(())
    }
}
