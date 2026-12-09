//! Counting the candidates of a mark set's logs (`propose_redactions`): the bounded
//! counter of the first read (`Counter`), the exact counts of the second (`Counts`),
//! and the proposals they give.

use std::collections::HashMap;

use l2d_core::marks::MarkSet;
use l2d_core::memory::{PROCESS_BASELINE_BYTES, exact};
use l2d_core::{L2dError, MemoryBudget};

use super::candidates::cut;
use super::{
    FragmentKind, LogSink, LogView, MarkSide, RedactionInput, RedactionProposal,
    RedactionProposals, RedactionSettings, marks_bytes, read_logs,
};

// --- Counting ---------------------------------------------------------------------------

/// The marked and unmarked logs a candidate occurs in.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Counts {
    marked: u64,
    unmarked: u64,
}

/// The bounded counter of the first read (module documentation, "Counting").
struct Counter {
    table: HashMap<Box<str>, u64>,
    /// Fragments held at most: twice the slots.
    full: usize,
    slots: usize,
    dropped: u64,
    scratch: Vec<u64>,
}

impl Counter {
    fn new(slots: usize) -> Self {
        let full = 2 * slots;
        Self {
            table: HashMap::with_capacity(full),
            full,
            slots,
            dropped: 0,
            scratch: Vec::with_capacity(full),
        }
    }

    fn add(&mut self, fragment: &str) {
        if let Some(count) = self.table.get_mut(fragment) {
            *count += 1;
            return;
        }
        self.table.insert(fragment.into(), 1);
        if self.table.len() >= self.full {
            self.prune();
        }
    }

    /// Takes the count of the slot-plus-first largest off every count and drops the
    /// fragments left at zero: at most `slots` stay.
    fn prune(&mut self) {
        self.scratch.clear();
        self.scratch.extend(self.table.values().copied());
        let (_, cut, _) = self
            .scratch
            .select_nth_unstable_by(self.slots, |a, b| b.cmp(a));
        let cut = *cut;
        self.table.retain(|_, count| {
            *count -= cut.min(*count);
            *count > 0
        });
        self.dropped += cut;
    }
}

/// A sink that hands each log's text and side to a function, holding `beside`.
struct SideSink<'m, F: FnMut(&str, MarkSide)> {
    marks: &'m MarkSet,
    beside: u64,
    each: F,
}

impl<F: FnMut(&str, MarkSide)> LogSink for SideSink<'_, F> {
    fn log(&mut self, view: &LogView<'_>) -> Result<(), L2dError> {
        (self.each)(view.text, MarkSide::of(self.marks, view)?);
        Ok(())
    }

    fn beside(&mut self) -> u64 {
        self.beside
    }
}
/// Proposes redactions for the mark set `marks` on the input or store it was made on
/// (requirement 16.4; module documentation).
///
/// The input is checked first: a file by [`MarkSet::require_input`] on its summary, an
/// archive by its content hash and entry patterns when it is opened, a store by
/// [`MarkSet::require_store`] before the first read and after the second. A frame or
/// archive that does not hold the mark set's selected logs is refused.
///
/// - [`L2dError::InvalidInput`]: settings out of range.
/// - [`L2dError::Refused`]: another input or store, or a source of the other kind; the
///   counters and the marked logs do not fit what `budget` leaves (with the figures,
///   before anything is counted); the bounded counter dropped too much to be sure of
///   every fragment that qualifies (with the figures); an input that changed between
///   the two reads; and what the reader of an archive or store refuses.
///
/// The budget holds afterwards what it held before.
pub fn propose_redactions(
    marks: &MarkSet,
    input: RedactionInput<'_>,
    settings: &RedactionSettings,
    budget: &mut MemoryBudget,
) -> Result<RedactionProposals, L2dError> {
    let held = budget.held_bytes();
    let proposed = propose(marks, &input, settings, budget, held);
    budget.hold(held);
    proposed
}

fn propose(
    marks: &MarkSet,
    input: &RedactionInput<'_>,
    settings: &RedactionSettings,
    budget: &mut MemoryBudget,
    held: u64,
) -> Result<RedactionProposals, L2dError> {
    settings.validate()?;
    let name = marks.name();
    match input {
        RedactionInput::File { summary, logs } => marks.require_file(summary, logs, budget)?,
        RedactionInput::Store(store) => marks.require_store(*store, budget)?,
        RedactionInput::Archive { .. } => {}
    }
    let counters = settings.counters_bytes();
    let of_marks = marks_bytes(marks);
    let left = budget.left_bytes();
    if counters + of_marks > left {
        return Err(L2dError::Refused {
            reason: format!(
                "proposing redactions for the mark set `{name}` needs {} beside what is held: \
                 {} for its counters ({} slots, fragments of at most {} bytes) and {} for the \
                 marked logs it names; but the memory limit of {} leaves {} beside the {} held \
                 and the {} kept for the tool itself; nothing was counted (fewer counter \
                 slots or shorter fragments take less)",
                exact(counters + of_marks),
                exact(counters),
                settings.counter_slots,
                settings.max_fragment_bytes,
                exact(of_marks),
                exact(budget.limit_bytes()),
                exact(left),
                exact(held),
                exact(PROCESS_BASELINE_BYTES)
            ),
        });
    }
    // What is held beside the batches; an archive's reader also puts the caller's
    // holding beside them, since it sets what is held itself.
    let beside = counters + of_marks;
    let operation = "proposing redactions";

    // First read: the marked logs' candidates in the bounded counter. A de-selected log
    // is on neither side (16.3).
    let mut counter = Counter::new(settings.counter_slots);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(settings.max_fragments_per_log);
    let (mut marked_logs, mut unmarked_logs, mut deselected_logs) = (0u64, 0u64, 0u64);
    let mut first = SideSink {
        marks,
        beside,
        each: |text: &str, side: MarkSide| match side {
            MarkSide::Deselected => deselected_logs += 1,
            MarkSide::Unmarked => unmarked_logs += 1,
            MarkSide::Marked => {
                marked_logs += 1;
                cut(text, settings, &mut ranges);
                for &(start, end) in &ranges {
                    counter.add(&text[start..end]);
                }
            }
        },
    };
    let mut archive = read_logs(operation, marks, input, held, budget, &mut first)?;
    if marked_logs != marks.selected_count() {
        return Err(L2dError::Refused {
            reason: format!(
                "the mark set `{name}` names {} marked logs that are not de-selected, but {} \
                 of them are among the {} logs read; read the input as it was read when it \
                 was marked",
                marks.selected_count(),
                marked_logs,
                marked_logs + unmarked_logs
            ),
        });
    }
    let (min_marked, min_unmarked) = settings.thresholds(marked_logs, unmarked_logs);
    if counter.dropped >= min_marked {
        return Err(L2dError::Refused {
            reason: format!(
                "the counters of {} slots took up to {} off the count of a fragment while \
                 counting the {marked_logs} marked logs of `{name}`, which is not below the \
                 {min_marked} marked logs a proposal needs: a fragment that qualifies may \
                 have been lost; give the counters more slots (each takes about {} bytes) or \
                 ask for a higher share of marked logs",
                settings.counter_slots,
                counter.dropped,
                settings.counters_bytes() / settings.counter_slots as u64
            ),
        });
    }
    let dropped = counter.dropped;
    let candidates: Vec<Box<str>> = counter
        .table
        .drain()
        .filter(|(_, count)| count + dropped >= min_marked)
        .map(|(fragment, _)| fragment)
        .collect();
    drop(counter);
    let candidate_count = candidates.len() as u64;

    // Second read: the candidates counted exactly on both sides.
    let mut proposals = Vec::new();
    if !candidates.is_empty() {
        let mut counts: HashMap<Box<str>, Counts> = HashMap::with_capacity(candidates.len());
        counts.extend(
            candidates
                .into_iter()
                .map(|fragment| (fragment, Counts::default())),
        );
        let (mut marked_again, mut unmarked_again) = (0u64, 0u64);
        let mut second = SideSink {
            marks,
            beside,
            each: |text: &str, side: MarkSide| {
                let marked = match side {
                    MarkSide::Deselected => return,
                    MarkSide::Marked => true,
                    MarkSide::Unmarked => false,
                };
                if marked {
                    marked_again += 1;
                } else {
                    unmarked_again += 1;
                }
                cut(text, settings, &mut ranges);
                for &(start, end) in &ranges {
                    if let Some(count) = counts.get_mut(&text[start..end]) {
                        if marked {
                            count.marked += 1;
                        } else {
                            count.unmarked += 1;
                        }
                    }
                }
            },
        };
        archive = read_logs(operation, marks, input, held, budget, &mut second)?;
        if (marked_again, unmarked_again) != (marked_logs, unmarked_logs) {
            return Err(L2dError::Refused {
                reason: format!(
                    "the input of the mark set `{name}` changed between the two reads of the \
                     redaction proposals: {marked_logs} marked and {unmarked_logs} unmarked \
                     logs the first time, {marked_again} and {unmarked_again} the second"
                ),
            });
        }
        if let RedactionInput::Store(store) = input {
            marks.require_store(*store, budget)?;
        }
        proposals = counts
            .into_iter()
            .filter(|(_, count)| count.marked >= min_marked && count.unmarked >= min_unmarked)
            .map(|(fragment, count)| RedactionProposal {
                kind: FragmentKind::of(&fragment),
                fragment: fragment.into(),
                marked: count.marked,
                unmarked: count.unmarked,
            })
            .collect();
        proposals.sort_by(|a, b| {
            b.marked
                .cmp(&a.marked)
                .then(b.unmarked.cmp(&a.unmarked))
                .then(b.fragment.len().cmp(&a.fragment.len()))
                .then(a.fragment.cmp(&b.fragment))
        });
    }
    Ok(RedactionProposals {
        proposals,
        marked_logs,
        unmarked_logs,
        deselected_logs,
        min_marked,
        min_unmarked,
        settings: *settings,
        counters_bytes: counters,
        dropped,
        candidates: candidate_count,
        archive,
    })
}
