//! Heap bounds while fitting from marked archives and stores or refusing expanding redactions.
//! The redaction test followed the Review round 2 banner, now in `archive_batches.rs`.

use super::*;

/// What the double charges for its frame: once per batch, and per row beside twice the
/// text and the id.
const DOUBLE_FIXED_BYTES: u64 = 64 * 1024;
const DOUBLE_ROW_BYTES: u64 = 64;

/// A store of the lines that cuts its batches to the budget, as `l2d-store` does.
struct BudgetStore {
    rows: Vec<(String, String)>,
    hash: String,
}

impl BudgetStore {
    fn new() -> Self {
        let rows: Vec<(String, String)> = (0..LOGS)
            .map(|index| {
                let text = line(index);
                (format!("{:x}", Sha256::digest(text.as_bytes())), text)
            })
            .collect();
        let mut ids: Vec<&str> = rows.iter().map(|(id, _)| id.as_str()).collect();
        ids.sort_unstable();
        let hash = format!("{:x}", Sha256::digest(ids.concat().as_bytes()));
        Self { rows, hash }
    }
}

impl MarkStore for BudgetStore {
    fn store_name(&self) -> &str {
        "budget"
    }

    fn content_sha256(&self, _budget: &mut MemoryBudget) -> Result<String, L2dError> {
        Ok(self.hash.clone())
    }

    fn phrase_ids(
        &self,
        phrase: &str,
        _id_bytes: u64,
        _budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&str),
    ) -> Result<(), L2dError> {
        for (id, text) in &self.rows {
            if text.contains(phrase) {
                each(id);
            }
        }
        Ok(())
    }

    fn text_batches(
        &self,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError> {
        let mut beside = beside;
        let mut next = 0;
        while next < self.rows.len() {
            let room = budget.left_bytes().saturating_sub(beside);
            let mut charged = DOUBLE_FIXED_BYTES;
            let mut end = next;
            while end < self.rows.len() && (end - next) < budget.max_batch_rows() as usize {
                let (id, text) = &self.rows[end];
                let row = DOUBLE_ROW_BYTES + 2 * (text.len() + id.len()) as u64 + per_row;
                if charged + row > room {
                    break;
                }
                charged += row;
                end += 1;
            }
            if end == next {
                return Err(L2dError::Refused {
                    reason: format!(
                        "reading the store in batches needs {} for one row beside the {} the \
                         caller holds, but {} is left",
                        exact(DOUBLE_FIXED_BYTES + DOUBLE_ROW_BYTES + per_row + 300),
                        exact(beside),
                        exact(budget.left_bytes())
                    ),
                });
            }
            let chunk = &self.rows[next..end];
            let frame = DataFrame::new(vec![
                Column::new(
                    "seq".into(),
                    (next..end).map(|row| row as i64).collect::<Vec<_>>(),
                ),
                Column::new(
                    "id".into(),
                    chunk.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
                ),
                Column::new(
                    "text".into(),
                    chunk
                        .iter()
                        .map(|(_, text)| text.as_str())
                        .collect::<Vec<_>>(),
                ),
            ])
            .unwrap();
            beside = each(&frame)?;
            next = end;
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    Completed,
    Refused,
}

/// Fits a score from `set` over `input` under a limit that leaves `usable` bytes beside
/// the baseline, and checks the heap growth against it.
fn fit_within(
    what: &str,
    set: &MarkSet,
    input: impl Fn() -> RedactionInput<'static>,
    usable: u64,
    batch_rows: Option<u64>,
) -> Outcome {
    let limit = BASELINE + usable;
    let memory = MemorySettings {
        memory_limit_bytes: Some(limit),
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
    let started = std::time::Instant::now();
    let (result, growth) = measure(|| fit_from_marks(set, None, input(), &settings(), &mut budget));
    let elapsed = started.elapsed();
    let (outcome, detail) = match &result {
        Ok(fit) => (
            Outcome::Completed,
            format!(
                "{} marked, {} other, {} rows fitted",
                fit.counts.marked,
                fit.counts.other,
                fit.scorer.fit_report().rows
            ),
        ),
        Err(L2dError::Refused { reason }) => (Outcome::Refused, reason.clone()),
        Err(other) => panic!("{other:?}"),
    };
    eprintln!(
        "16.12 fit {what:<7} batch {:>6}  usable {:>3} MiB  {:<9}  heap growth {:>6.2} MiB = {:>4.2} x usable  {elapsed:.1?}  {detail}",
        batch_rows.map_or("auto".to_string(), |rows| rows.to_string()),
        usable / MIB,
        format!("{outcome:?}"),
        growth as f64 / MIB as f64,
        growth as f64 / usable as f64,
    );
    assert!(
        growth <= usable,
        "fitting from {what}: the heap grew by {growth} bytes under a limit of {limit} bytes \
         that leaves {usable} bytes beside the baseline ({outcome:?}: {detail})"
    );
    assert_eq!(budget.held_bytes(), 0, "{what}: the budget is given back");
    drop(result);
    outcome
}

const LADDER: [u64; 6] = [2 * MIB, 4 * MIB, 6 * MIB, 8 * MIB, 16 * MIB, 64 * MIB];

#[test]
fn fitting_from_marks_over_an_archive_stays_within_its_memory_limit() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("archive");
    let path: &'static Path = Box::leak(scratch.archive().into_boxed_path());
    let zip: &'static ZipInputSettings = Box::leak(Box::new(ZipInputSettings::default()));
    let mut roomy =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    let (set, _) = MarkSet::mark_archive(
        "flagged",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "&m=0&".into(),
        },
        path,
        zip,
        &mut roomy,
    )
    .unwrap();
    assert_eq!(set.count(), 4_004);
    let mut outcomes = Vec::new();
    for usable in LADDER {
        for batch_rows in [None, Some(1_024)] {
            outcomes.push((
                usable,
                fit_within(
                    "archive",
                    &set,
                    || RedactionInput::Archive {
                        path,
                        settings: zip,
                    },
                    usable,
                    batch_rows,
                ),
            ));
        }
    }
    let of = |usable| {
        outcomes
            .iter()
            .filter(|(u, _)| *u == usable)
            .map(|(_, outcome)| *outcome)
            .collect::<Vec<_>>()
    };
    assert_eq!(of(64 * MIB), [Outcome::Completed; 2]);
    assert_eq!(of(2 * MIB), [Outcome::Refused; 2]);

    // The archive's batches are charged far above what they take (6 x the text and 500
    // bytes a row), so copies taken without room do not show in the heap on this ladder.
    // What shows is where the fit is refused: with the room for the copies of the first
    // batch kept beside the archive, a limit that leaves no room for a batch beside them
    // is refused before the first batch is read, not after reading it.
    let memory = MemorySettings {
        memory_limit_bytes: Some(BASELINE + 6 * MIB),
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
    let reason = match fit_from_marks(
        &set,
        None,
        RedactionInput::Archive {
            path,
            settings: zip,
        },
        &settings(),
        &mut budget,
    ) {
        Err(L2dError::Refused { reason }) => reason,
        other => panic!("{other:?}"),
    };
    assert!(reason.contains("before the first batch"), "{reason}");
    assert!(reason.contains("room it keeps"), "{reason}");
}

#[test]
fn fitting_from_marks_over_a_store_stays_within_its_memory_limit() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let store: &'static BudgetStore = Box::leak(Box::new(BudgetStore::new()));
    let mut roomy =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    let set = MarkSet::mark_store(
        "flagged",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "&m=0&".into(),
        },
        store,
        &mut roomy,
    )
    .unwrap();
    assert_eq!(set.count(), 4_004);
    let mut outcomes = Vec::new();
    for usable in LADDER {
        for batch_rows in [None, Some(1_024)] {
            outcomes.push((
                usable,
                fit_within(
                    "store",
                    &set,
                    || RedactionInput::Store(store),
                    usable,
                    batch_rows,
                ),
            ));
        }
    }
    let of = |usable| {
        outcomes
            .iter()
            .filter(|(u, _)| *u == usable)
            .map(|(_, outcome)| *outcome)
            .collect::<Vec<_>>()
    };
    assert_eq!(of(64 * MIB), [Outcome::Completed; 2]);
    assert_eq!(of(2 * MIB), [Outcome::Refused; 2]);
}

#[test]
fn expanding_redactions_are_refused_before_the_first_replacement() {
    use l2d_baseline::redact::RedactionRules;
    use l2d_baseline::{BaselineScorer, FitError};
    use l2d_core::{LogRecord, LogsFrame, RedactionKind, RedactionRule};
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let roomy = MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * GIB)).unwrap();
    // Two empty matches compose to a 4 MiB intermediate from just 1 KiB;
    // the single-rule case exercises a much larger first replacement.
    for (length, count) in [(128 * 1024, 1), (1024, 2)] {
        let rows: Vec<_> = (0..10)
            .map(|i| LogRecord {
                text: format!("{i}{}", "a".repeat(length)),
                label: if i < 5 { Label::Good } else { Label::Bad },
                group: None,
                first_position: i + 1,
                occurrences: 1,
            })
            .collect();
        let logs = LogsFrame::from_records(&rows).unwrap();
        let rules = RedactionRules::new(
            (0..count)
                .map(|_| RedactionRule {
                    kind: RedactionKind::Pattern,
                    fragment: "(?:)".into(),
                    placeholder: "x".repeat(64),
                })
                .collect(),
            &roomy,
        )
        .unwrap();
        let settings = MemorySettings {
            memory_limit_bytes: Some(BASELINE + 64 * 1024),
            ..MemorySettings::default()
        };
        let budget = MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).unwrap();
        let (result, growth) = measure(|| {
            BaselineScorer::fit_redacted_with(
                &logs,
                &[],
                &BaselineSettings {
                    buckets: 64,
                    ..BaselineSettings::default()
                },
                &rules,
                &budget,
            )
        });
        assert!(matches!(
            result,
            Err(FitError::Memory(L2dError::Refused { .. }))
        ));
        eprintln!(
            "redaction rules={count} input={length} peak={growth} room={}",
            budget.left_bytes()
        );
        assert!(
            growth <= budget.left_bytes(),
            "replacement allocated {growth} before refusing with {} left",
            budget.left_bytes()
        );
    }
}
