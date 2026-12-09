//! Fitting a score from a mark set (`fit_from_marks`, `fit`): the checks of the mark
//! sets and of the input, what the fit holds before it reads, the read through the
//! collector, the counts it needs, and the scorer fitted on the collected logs.

use std::collections::HashMap;

use l2d_core::marks::{
    MarkSet, MarkedSource, REGEX_DFA_SIZE_LIMIT, REGEX_HELD_BYTES, REGEX_SIZE_LIMIT,
};
use l2d_core::memory::exact;
use l2d_core::{InputSummary, L2dError, LogsFrame, MemoryBudget};
use regex::{Regex, RegexBuilder};

use crate::redact::{RedactionInput, RedactionRules, marks_bytes, read_logs};
use crate::scorer::{BaselineScorer, MIN_LABELLED, MIN_PER_LABEL};

use super::collector::Room;
use super::{
    Collector, GroupKeyRule, MarkFit, MarkFitCounts, MarkFitSettings, MarkSetOrigin, OPERATION,
    OtherClass, READING, ROW_BYTES, STORE_ROW_BYTES,
};

fn compile_group_pattern(pattern: &str) -> Result<Regex, L2dError> {
    RegexBuilder::new(pattern)
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
        .build()
        .map_err(|error| L2dError::InvalidInput {
            detail: format!("the group-key pattern `{pattern}` cannot be used: {error}"),
        })
}

/// Fits a score from the mark set `marks` on the input or store it was made on
/// (requirements 16.6, 16.7, 16.8; module documentation): the baseline scorer with the
/// mark set's redaction rules, on its marked logs after de-selection, against the logs
/// `other` marks when it is given (a mark set of the other label on the same input or
/// store) and else against the unmarked logs of the same input or store.
///
/// The input is checked first: a file by `MarkSet::require_input` on its summary, an
/// archive by its content hash and entry patterns when it is opened, a store by
/// `MarkSet::require_store` before and after the read.
///
/// - [`L2dError::InvalidInput`]: `other` has the same label; a group-key pattern that
///   cannot be used; settings out of range.
/// - [`L2dError::Refused`]: `other` was made on another input or store; another input,
///   or one read otherwise; the marked logs are not all among the logs read; fewer than
///   10 logs or fewer than 5 of a label after de-selection (16.8, with the counts); what
///   the fit holds does not fit the memory limit (with the figures).
///
/// The budget holds afterwards what it held before.
pub fn fit_from_marks(
    marks: &MarkSet,
    other: Option<&MarkSet>,
    input: RedactionInput<'_>,
    settings: &MarkFitSettings,
    budget: &mut MemoryBudget,
) -> Result<MarkFit, L2dError> {
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "mark-set training",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    let held = budget.held_bytes();
    let fitted = fit(marks, other, &input, settings, budget, held);
    budget.hold(held);
    guard.finish()?;
    fitted
}

fn fit(
    marks: &MarkSet,
    other: Option<&MarkSet>,
    input: &RedactionInput<'_>,
    settings: &MarkFitSettings,
    budget: &mut MemoryBudget,
    held: u64,
) -> Result<MarkFit, L2dError> {
    let name = marks.name();
    if let Some(other) = other {
        if other.label() == marks.label() {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the mark set `{}` has the label {} of the mark set `{name}`; a score is \
                     fitted against marks of the other label",
                    other.name(),
                    other.label().as_str()
                ),
            });
        }
        if !other.source().same_history(marks.source()) {
            let describe = |source: &MarkedSource| match source {
                MarkedSource::Input(input) => {
                    format!(
                        "the input {} (SHA-256 {})",
                        input.path, input.content_sha256
                    )
                }
                MarkedSource::Store(store) => {
                    format!(
                        "the store {} (SHA-256 {})",
                        store.name, store.content_sha256
                    )
                }
            };
            return Err(L2dError::Refused {
                reason: format!(
                    "the mark set `{}` was made on {}, the mark set `{name}` on {}; a score \
                     is fitted against marks of the same logs",
                    other.name(),
                    describe(other.source()),
                    describe(marks.source())
                ),
            });
        }
    }
    match input {
        RedactionInput::File { summary, logs } => marks.require_file(summary, logs, budget)?,
        RedactionInput::Store(store) => marks.require_store(*store, budget)?,
        RedactionInput::Archive { .. } => {}
    }

    let rule = settings
        .group_key
        .clone()
        .unwrap_or_else(|| GroupKeyRule::default_for(input));
    let rules = RedactionRules::of_mark_set(marks, budget)?;
    let pattern_bytes = if matches!(rule, GroupKeyRule::Pattern { .. }) {
        REGEX_HELD_BYTES
    } else {
        0
    };
    let fixed =
        marks_bytes(marks) + other.map_or(0, marks_bytes) + rules.held_bytes() + pattern_bytes;
    if fixed > budget.left_bytes() {
        return Err(L2dError::Refused {
            reason: format!(
                "{OPERATION} `{name}` holds {} before it reads a log (the mark sets, the \
                 redaction rules and a group-key pattern), but the memory limit of {} leaves \
                 {}; nothing was read",
                exact(fixed),
                exact(budget.limit_bytes()),
                exact(budget.left_bytes())
            ),
        });
    }
    let pattern = match &rule {
        GroupKeyRule::Pattern { pattern } => Some(compile_group_pattern(pattern)?),
        _ => None,
    };

    let mut collector = Collector {
        marks,
        other,
        rule: &rule,
        pattern: pattern.as_ref(),
        fixed,
        rows: Vec::new(),
        rows_bytes: 0,
        base: budget.left_bytes(),
        room_rule: Room::of(input, &rule),
        per_row: if matches!(input, RedactionInput::Store(_)) {
            ROW_BYTES + STORE_ROW_BYTES
        } else {
            0
        },
        counts: MarkFitCounts::default(),
        marked_seen: 0,
        other_seen: 0,
        by_text: matches!(input, RedactionInput::Store(_)).then(HashMap::new),
        room: matches!(input, RedactionInput::File { .. }).then(|| budget.left_bytes()),
        archive: matches!(input, RedactionInput::Archive { .. }),
        besides: Vec::new(),
        batch_rows: 0,
        batches: Vec::new(),
    };
    // A file's frame is held by the caller already; an archive's reader and a store
    // put what the collector holds (`fixed` among it) and the room for the copies of
    // the next batch beside their batches, and a store charges `per_row` for each copy.
    let archive = read_logs(READING, marks, input, held, budget, &mut collector)?;
    if let RedactionInput::Store(store) = input {
        marks.require_store(*store, budget)?;
    }
    let Collector {
        rows,
        rows_bytes,
        counts,
        marked_seen,
        other_seen,
        batches: archive_batches,
        ..
    } = collector;
    for (set, seen) in [(Some(marks), marked_seen), (other, other_seen)] {
        let Some(set) = set else { continue };
        if seen != set.selected_count() {
            return Err(L2dError::Refused {
                reason: format!(
                    "the mark set `{}` names {} marked logs that are not de-selected, but {seen} \
                     of them are among the {} logs read; read the input as it was read when it \
                     was marked",
                    set.name(),
                    set.selected_count(),
                    counts.read
                ),
            });
        }
    }

    let other_class = match other {
        None => OtherClass::Unmarked,
        Some(other) => OtherClass::MarkSet {
            name: other.name().to_string(),
        },
    };
    if counts.marked < MIN_PER_LABEL
        || counts.other < MIN_PER_LABEL
        || counts.marked + counts.other < MIN_LABELLED
    {
        let conflicting = if counts.conflicting > 0 {
            format!(", {} on both sides", counts.conflicting)
        } else {
            String::new()
        };
        return Err(L2dError::Refused {
            reason: format!(
                "{OPERATION} `{name}` needs at least {MIN_LABELLED} labelled logs and at least \
                 {MIN_PER_LABEL} of each label (requirement 2.3); after de-selection it has {} \
                 marked logs ({} marked, {} de-selected{conflicting}) and {} logs of the other \
                 class ({other_class}); nothing was fitted",
                counts.marked,
                marks.count(),
                marks.deselected().len() + marks.deselected_id_count(),
                counts.other
            ),
        });
    }

    // The records are copied into the logs frame: both exist until the records go.
    budget.hold(held + fixed + rows_bytes);
    budget.require_whole(
        rows_bytes,
        "building the logs frame of a fit from a mark set",
    )?;
    let logs = LogsFrame::from_records(&rows)?;
    drop(rows);
    budget.hold(held + fixed + rows_bytes);

    let summary = match (input, &archive) {
        (RedactionInput::File { summary, .. }, _) => (*summary).clone(),
        (RedactionInput::Archive { .. }, Some(archive)) => archive.input.clone(),
        _ => {
            let store = marks.store().map_or_else(Default::default, |store| {
                (
                    format!("store:{}", store.name),
                    store.content_sha256.clone(),
                )
            });
            InputSummary {
                source_path: store.0.into(),
                records: counts.read,
                distinct_texts: counts.read,
                content_sha256: store.1,
                skipped: Vec::new(),
                label_conflicts: 0,
            }
        }
    };
    let scorer = BaselineScorer::fit_redacted_with(
        &logs,
        std::slice::from_ref(&summary),
        &settings.baseline,
        &rules,
        budget,
    )?;
    let origin = MarkSetOrigin::new(
        marks.clone(),
        marks.to_file_bytes()?,
        other
            .map(|other| other.to_file_bytes().map(|bytes| (other.clone(), bytes)))
            .transpose()?,
        counts,
    );
    Ok(MarkFit {
        scorer: scorer.with_origin(origin),
        logs,
        counts,
        other_class,
        group_key: rule,
        archive,
        archive_batches,
    })
}
