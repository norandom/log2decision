//! Tests of section Proposals, whose banner is in `proposals.rs`: settings out of range
//! are invalid input, and an input that is not the mark set's is refused: a changed
//! file, a frame with fewer logs, an archive for a mark set of a file, or a file for a
//! mark set of a store.

use super::*;

#[test]
fn settings_out_of_range_are_invalid_input() {
    let (set, logs, summary, mut budget) = mark_fixture(SQL_INJECTION);
    for settings in [
        RedactionSettings {
            min_marked_share: 0.0,
            ..RedactionSettings::default()
        },
        RedactionSettings {
            min_unmarked_share: 1.5,
            ..RedactionSettings::default()
        },
        RedactionSettings {
            min_marked_share: f64::NAN,
            ..RedactionSettings::default()
        },
        RedactionSettings {
            counter_slots: 0,
            ..RedactionSettings::default()
        },
        RedactionSettings {
            max_fragment_bytes: 0,
            ..RedactionSettings::default()
        },
        RedactionSettings {
            max_fragments_per_log: 0,
            ..RedactionSettings::default()
        },
    ] {
        let error = propose_redactions(
            &set,
            RedactionInput::File {
                logs: &logs,
                summary: &summary,
            },
            &settings,
            &mut budget,
        )
        .unwrap_err();
        assert!(matches!(error, L2dError::InvalidInput { .. }), "{error:?}");
    }
}

#[test]
fn an_input_that_is_not_the_mark_sets_is_refused() {
    let scratch = Scratch::new("changed");
    let (set, _, _, _) = mark_fixture(SQL_INJECTION);
    let mut text = std::fs::read_to_string(fixture_path()).unwrap();
    text = text.replacen("pagina=1,", "pagina=2,", 1);
    let changed = scratch.dir.join("changed.csv");
    std::fs::write(&changed, text).unwrap();
    let mut budget = budget();
    let (logs, summary, _) = LabelledAdapter::new(LabelledFormat::Csv)
        .read_with(&changed, &mut budget)
        .unwrap();
    let error = propose_redactions(
        &set,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    let L2dError::Refused { reason } = &error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains(&summary.content_sha256), "{reason}");
    assert!(
        reason.contains(&set.input().unwrap().content_sha256),
        "{reason}"
    );

    // A frame of the right input that lacks marked logs (the hash agrees, the logs do
    // not): refused, naming the marked logs found and expected.
    let (logs, summary, _) = read_fixture();
    let head = LogsFrame::new(logs.frame().head(Some(50))).unwrap();
    let error = propose_redactions(
        &set,
        RedactionInput::File {
            logs: &head,
            summary: &summary,
        },
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    assert!(
        matches!(&error, L2dError::Refused { reason }
            if reason.contains("marked logs") && reason.contains(&set.selected_count().to_string())),
        "{error:?}"
    );

    // A mark set of a file is refused for an archive, and one of an input for a store.
    let archive = scratch.archive("fixture.zip", &[("fixture.log", &fixture_lines())]);
    let error = propose_redactions(
        &set,
        RedactionInput::Archive {
            path: &archive,
            settings: &ZipInputSettings::default(),
        },
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
    let store = FixtureStore::new(&texts(&read_fixture().0));
    let error = propose_redactions(
        &set,
        RedactionInput::Store(&store),
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
}
