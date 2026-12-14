//! The other test of section A store, whose banner is in `main.rs` above
//! `unreadable_spilled_marks_fail_the_actual_matching_consumer`: a mark set made from a
//! store gives the proposals of the same logs as the file, and is refused for an input.

use super::*;

#[test]
fn a_store_mark_set_gives_the_proposals_of_the_same_logs() {
    let (set, logs, summary, mut budget) = mark_fixture(SQL_INJECTION);
    let from_file = propose_file(
        &set,
        &logs,
        &summary,
        &mut budget,
        &RedactionSettings::default(),
    );
    let store = FixtureStore::new(&texts(&logs));
    let stored = MarkSet::mark_store(
        "attacks",
        Label::Bad,
        MarkQuery::Regex {
            pattern: SQL_INJECTION.into(),
        },
        &store,
        &mut budget,
    )
    .unwrap();
    assert_eq!(stored.count(), set.count());
    let held = budget.held_bytes();
    let from_store = propose_redactions(
        &stored,
        RedactionInput::Store(&store),
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.held_bytes(), held);
    assert_eq!(table(&from_store), table(&from_file));
    assert!(from_store.archive.is_none());
    // A mark set of a store is refused for an input.
    let error = propose_redactions(
        &stored,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
}
