//! The memory limit: marked positions that do not fit are refused with the figures, and
//! a save over a file whose comparison read does not fit the budget is refused and
//! leaves that file as it was.

use super::*;

#[test]
fn marked_positions_that_do_not_fit_are_refused_with_the_figures() {
    let (logs, summary, _) = read(&fixture_path());
    // A limit of the tool's own share and 64 KiB, of which nearly all is held: the
    // positions of every log do not fit.
    let settings = MemorySettings {
        memory_limit_bytes: Some(l2d_core::memory::PROCESS_BASELINE_BYTES + 64 * 1024),
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&settings, || Ok(8 << 30)).unwrap();
    budget.hold(64 * 1024 - 100);
    let error = MarkSet::mark(
        "everything",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "tienda1".into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains("marked positions"), "{reason}");
    assert!(reason.contains("memory limit"), "{reason}");
}

/// Saving is held to the budget (review of task 1.21, round 1): the comparison read of a
/// file of the same name is counted as loading is, and refused with the figures when it
/// does not fit, leaving that file as it was; a new file is written as a stream.
#[test]
fn a_save_over_a_file_that_does_not_fit_the_budget_is_refused_and_leaves_it() {
    let scratch = Scratch::new("save-budget");
    let paths = scratch.project();
    let mut set = mark(MarkQuery::Regex {
        pattern: DROP_TABLE_PATTERN.into(),
    });
    let saved = set.save(&paths, &budget()).unwrap();
    let before = std::fs::read(&saved).unwrap();
    let file_bytes = before.len() as u64;

    // A budget whose room is below 16 times the file: the comparison read does not fit.
    let settings = MemorySettings {
        memory_limit_bytes: Some(l2d_core::memory::PROCESS_BASELINE_BYTES + 1024 * 1024),
        ..MemorySettings::default()
    };
    let mut tight = MemoryBudget::observe_with(&settings, || Ok(8 << 30)).unwrap();
    tight.hold(1024 * 1024 - 16 * file_bytes + 1);
    set.deselect(&[8]).unwrap();
    let error = set.save(&paths, &tight).unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains("saving the mark set `attacks`"), "{reason}");
    assert!(reason.contains(&(16 * file_bytes).to_string()), "{reason}");
    assert_eq!(
        std::fs::read(&saved).unwrap(),
        before,
        "the old file is unchanged"
    );
    assert_eq!(
        std::fs::read_dir(paths.marks_dir()).unwrap().count(),
        1,
        "nothing else is left behind"
    );

    // With room for the comparison read and the write buffer (one after the other) it
    // is saved; a new name needs no comparison read.
    tight.hold(1024 * 1024 - (16 * file_bytes).max(l2d_core::marks::SAVE_BUFFER_BYTES));
    set.save(&paths, &tight).unwrap();
    assert_eq!(
        MarkSet::load(&paths, "attacks", &budget())
            .unwrap()
            .deselected(),
        [8]
    );
    // A new file is written through a buffer of `SAVE_BUFFER_BYTES`, whatever its size.
    let mut nothing_left = MemoryBudget::observe_with(&settings, || Ok(8 << 30)).unwrap();
    nothing_left.hold(1024 * 1024 - l2d_core::marks::SAVE_BUFFER_BYTES);
    let union = MarkSet::mark(
        "union",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &read(&fixture_path()).0,
        &read(&fixture_path()).1,
        &budget(),
    )
    .unwrap();
    union.save(&paths, &nothing_left).unwrap();
    nothing_left.hold(1024 * 1024 - l2d_core::marks::SAVE_BUFFER_BYTES + 1);
    let lower = MarkSet::mark(
        "lower",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "union select".into(),
        },
        &read(&fixture_path()).0,
        &read(&fixture_path()).1,
        &budget(),
    )
    .unwrap();
    let error = lower.save(&paths, &nothing_left).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
    assert!(!paths.mark_set_path("lower").exists());
}
