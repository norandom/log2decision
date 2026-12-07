//! Building a catalogue: from an input frame, an archive read batch by batch, or a
//! store, each feeding the spool, and the grouping of the spooled texts into clusters,
//! written as a new immutable catalogue directory.

use crate::polars::prelude::Column;
use crate::resource::{ResourceGuard, busy_choice};
use crate::selections::{Member, SelectionSet};
use crate::{InputSummary, L2dError, LogsFrame, MarkedSource, MemoryBudget};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::grouping::{Support, masked, protected, similarity};
use super::{
    ALGORITHM_REVISION, Pattern, PatternCatalogue, PatternCounts, PatternEngine, PatternMember,
    PatternSettings, PatternStore, Spool, checked, fail, finish, hash_file, json_hash,
};

struct Cluster {
    pattern: Pattern,
    tokens: Vec<String>,
    exemplar: Vec<String>,
    protected: Vec<String>,
}
impl PatternCatalogue {
    pub fn build_input(
        selection: &SelectionSet,
        logs: &LogsFrame,
        summary: &InputSummary,
        settings: &PatternSettings,
        destination: &Path,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("pattern input catalogue", busy_choice(), budget.usage())?;
        let before = budget.held_bytes();
        let result = (|| {
            let summary_bytes = summary.skipped.capacity() as u64 * 32
                + summary
                    .skipped
                    .iter()
                    .map(|s| s.reason.capacity() as u64)
                    .sum::<u64>()
                + summary.source_path.as_os_str().len() as u64 * 4
                + 128;
            let reserve = checked(
                checked(
                    settings.reservation(selection)?,
                    logs.frame().estimated_size() as u64 * 2,
                )?,
                summary_bytes,
            )?;
            budget.require_whole(reserve, "pattern catalogue and retained input")?;
            selection.require_input(summary, None)?;
            if let MarkedSource::Input(source) = selection.source() {
                source.require_interpretation(&crate::marks::InputInterpretation::file(
                    logs, budget,
                )?)?;
            }
            if hash_file(&summary.source_path)? != summary.content_sha256 {
                return Err(fail("input changed since selection"));
            }
            budget.hold(checked(before, reserve)?);
            Self::build(selection, settings, destination, budget, |spool, _| {
                spool.frame(logs)?;
                if hash_file(&summary.source_path)? != summary.content_sha256 {
                    return Err(fail("input changed during discovery"));
                }
                Ok(None)
            })
        })();
        budget.hold(before);
        finish(guard, result)
    }
    pub fn build_archive(
        selection: &SelectionSet,
        path: &Path,
        options: &crate::ZipInputSettings,
        settings: &PatternSettings,
        destination: &Path,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        Self::build_archive_reported(
            selection,
            path,
            options,
            settings,
            destination,
            budget,
            &mut |_| Ok(()),
        )
    }
    /// The unchanged catalogue builder with an observer for the actual archive plan.
    pub fn build_archive_reported(
        selection: &SelectionSet,
        path: &Path,
        options: &crate::ZipInputSettings,
        settings: &PatternSettings,
        destination: &Path,
        budget: &mut MemoryBudget,
        report: &mut dyn FnMut(&crate::BatchPlan) -> Result<(), L2dError>,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("pattern archive catalogue", busy_choice(), budget.usage())?;
        let before = budget.held_bytes();
        let result = (|| {
            let reserve = settings.reservation(selection)?;
            budget.require_whole(reserve, "pattern archive catalogue")?;
            budget.hold(checked(before, reserve)?);
            Self::build(selection, settings, destination, budget, |spool, budget| {
                let mut input = crate::ZipInput::open(path, options, budget)?;
                input.hold_beside(checked(before, reserve)?);
                input.spill_into(&spool.directory.join("archive-counts"), None)?;
                match selection.source() {
                    MarkedSource::Input(s)
                        if s.content_sha256 == input.content_sha256()
                            && s.archive_entries.as_ref() == Some(&options.entries) =>
                    {
                        s.require_interpretation(&crate::marks::InputInterpretation::archive(
                            options,
                        ))?;
                    }
                    _ => return Err(fail("selection archive source or scope differs")),
                }
                for batch in input.batches(budget) {
                    spool.frame(&batch?)?;
                }
                if let Some(plan) = input.batch_plan() {
                    report(plan)?;
                }
                // Final counts are in emitted-row order, including late duplicate occurrences.
                spool.order.seek(SeekFrom::Start(0)).map_err(fail)?;
                for chunk in input.occurrence_counts() {
                    for count in chunk? {
                        let mut bytes = [0; 8];
                        spool.order.read_exact(&mut bytes).map_err(fail)?;
                        let offset = u64::from_le_bytes(bytes);
                        if offset != u64::MAX {
                            if count == 0 {
                                return Err(fail("missing archive occurrence count"));
                            }
                            spool.file.seek(SeekFrom::Start(offset)).map_err(fail)?;
                            spool
                                .file
                                .write_all(&u64::from(count).to_le_bytes())
                                .map_err(fail)?;
                        }
                    }
                }
                let mut extra = [0];
                if spool.order.read(&mut extra).map_err(fail)? != 0 {
                    return Err(fail("archive count stream incomplete"));
                }
                let summary = input.finish();
                selection.require_input(&summary.input, Some(&options.entries))?;
                if hash_file(path)? != summary.input.content_sha256 {
                    return Err(fail("archive changed during discovery"));
                }
                Ok(None)
            })
        })();
        budget.hold(before);
        finish(guard, result)
    }
    pub fn build_store(
        selection: &SelectionSet,
        store: &dyn PatternStore,
        settings: &PatternSettings,
        destination: &Path,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("pattern store catalogue", busy_choice(), budget.usage())?;
        let before = budget.held_bytes();
        let result = (|| {
            let reserve = settings.reservation(selection)?;
            budget.require_whole(reserve, "pattern catalogue")?;
            selection.require_store(store, budget)?;
            budget.hold(checked(before, reserve)?);
            Self::build(selection, settings, destination, budget, |spool, budget| {
                let snapshot = store.pattern_snapshot(budget)?;
                store.pattern_batches(0, 0, budget, &mut |frame| {
                    let ids = frame.column("id").and_then(Column::str).map_err(fail)?;
                    let texts = frame.column("text").and_then(Column::str).map_err(fail)?;
                    let counts = frame
                        .column("occurrences")
                        .and_then(Column::u32)
                        .map_err(fail)?;
                    for ((id, text), count) in ids
                        .into_no_null_iter()
                        .zip(texts.into_no_null_iter())
                        .zip(counts.into_no_null_iter())
                    {
                        spool.add(&Member::StoreId(id.into()), text, u64::from(count))?;
                    }
                    Ok(0)
                })?;
                selection.require_store(store, budget)?;
                if store.pattern_snapshot(budget)? != snapshot {
                    return Err(fail("store occurrence snapshot changed during discovery"));
                }
                Ok(Some(snapshot))
            })
        })();
        budget.hold(before);
        finish(guard, result)
    }
    fn build(
        selection: &SelectionSet,
        settings: &PatternSettings,
        destination: &Path,
        budget: &mut MemoryBudget,
        feed: impl FnOnce(&mut Spool<'_>, &mut MemoryBudget) -> Result<Option<String>, L2dError>,
    ) -> Result<Self, L2dError> {
        if destination.exists() {
            return Err(fail(
                "destination exists; use a new immutable catalogue directory",
            ));
        }
        // A uniquely created sibling is never externally visible as a finished artifact.
        let parent = destination
            .parent()
            .ok_or_else(|| fail("catalogue requires parent directory"))?;
        fs::create_dir_all(parent).map_err(fail)?;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let staging = parent.join(format!(
            ".patterns-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&staging).map_err(fail)?;
        let result = (|| {
            budget.note_spill();
            let mut spool = Spool::new(selection, &staging.join("spool"), settings.max_text_bytes)?;
            let source_data_revision = feed(&mut spool, budget)?;
            let mut clusters: Vec<Cluster> = Vec::new();
            let mut support = Support::default();
            let mut ungrouped = PatternCounts::default();
            let mut members = File::create(staging.join("members.jsonl")).map_err(fail)?;
            for (i, member) in selection.members().iter().enumerate() {
                let (text, occurrences) = spool.read(i)?;
                let words = masked(&text, &settings.masks);
                let signature = protected(&text);
                let review = selection.review().and_then(|r| {
                    r.decisions
                        .binary_search_by(|d| d.member.cmp(member))
                        .ok()
                        .map(|i| r.decisions[i].state)
                });
                // Reuse exact-text assignments, so template evolution cannot split duplicates.
                let digest: [u8; 32] = Sha256::digest(text.as_bytes()).into();
                let existing = support.seen.get(&digest).map(|(g, _)| *g);
                let mut best = None;
                let mut score = 0;
                if let Some(g) = existing {
                    best = g;
                    score = 1000;
                } else {
                    for (id, c) in clusters.iter().enumerate() {
                        if c.protected != signature {
                            continue;
                        }
                        let s = similarity(
                            settings.engine,
                            if settings.engine == PatternEngine::DrainStyle {
                                &c.tokens
                            } else {
                                &c.exemplar
                            },
                            &words,
                        );
                        // Equal scores retain the earliest canonical cluster.
                        if s >= settings.similarity_per_mille && (best.is_none() || s > score) {
                            best = Some(id);
                            score = s;
                        }
                    }
                    if best.is_none() && clusters.len() < settings.max_patterns {
                        let id = clusters.len();
                        clusters.push(Cluster {
                            pattern: Pattern {
                                id,
                                template: words.concat(),
                                representative: text.clone(),
                                variable_examples: Vec::new(),
                                boundary_example: text.clone(),
                                minimum_similarity_per_mille: 1000,
                                differing_literals: Vec::new(),
                                possible_outcome_collision: false,
                                counts: PatternCounts::default(),
                            },
                            tokens: words.clone(),
                            exemplar: words.clone(),
                            protected: signature,
                        });
                        best = Some(id);
                        score = 1000;
                    }
                }
                if let Some(id) = best {
                    let c = &mut clusters[id];
                    let p = &mut c.pattern;
                    if text != p.representative
                        && p.variable_examples.len() < 2
                        && !p.variable_examples.contains(&text)
                    {
                        p.variable_examples.push(text.clone());
                    }
                    if score < p.minimum_similarity_per_mille {
                        p.minimum_similarity_per_mille = score;
                        p.boundary_example = text.clone();
                    }
                    if c.tokens.len() == words.len() {
                        for (a, b) in c.tokens.iter_mut().zip(&words) {
                            if a != b {
                                if a != "<*>" && b != "<*>" {
                                    p.possible_outcome_collision = true;
                                    if p.differing_literals.len() < 8 {
                                        p.differing_literals.push(format!("{a} -> {b}"));
                                    }
                                }
                                *a = "<*>".into();
                            }
                        }
                        p.template = c.tokens.concat();
                    } else {
                        p.possible_outcome_collision = true;
                        p.template = "[variable structure; inspect members]".into();
                    }
                    support.add(&text, best, review, &mut p.counts, occurrences)?;
                } else {
                    support.add(&text, None, review, &mut ungrouped, occurrences)?;
                }
                let row = PatternMember {
                    member: member.clone(),
                    pattern: best,
                    text,
                    occurrences,
                    review,
                };
                serde_json::to_writer(&mut members, &row).map_err(fail)?;
                members.write_all(b"\n").map_err(fail)?;
            }
            members.sync_all().map_err(fail)?;
            drop(members);
            drop(spool);
            fs::remove_file(staging.join("spool")).map_err(fail)?;
            fs::remove_file(staging.join("spool.order")).map_err(fail)?;
            let mut catalogue = Self {
                format: 1,
                algorithm_revision: ALGORITHM_REVISION.into(),
                selection_revision: selection.revision(budget)?,
                source: selection.source().clone(),
                source_data_revision,
                completeness: selection.completeness().clone(),
                settings: settings.clone(),
                occurrence_basis: if matches!(selection.source(), MarkedSource::Store(_)) {
                    "stored_occurrences"
                } else {
                    "input_occurrences"
                }
                .into(),
                patterns: clusters.into_iter().map(|c| c.pattern).collect(),
                ungrouped,
                selected_members: selection.members().len() as u64,
                memberships_sha256: hash_file(&staging.join("members.jsonl"))?,
                revision: String::new(),
            };
            catalogue.revision = json_hash(&catalogue)?;
            let mut manifest = File::create(staging.join("manifest.json")).map_err(fail)?;
            serde_json::to_writer(&mut manifest, &catalogue).map_err(fail)?;
            manifest.sync_all().map_err(fail)?;
            drop(manifest);
            fs::rename(&staging, destination).map_err(fail)?;
            Ok(catalogue)
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&staging);
        }
        result
    }
}
