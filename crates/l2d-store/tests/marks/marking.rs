//! Marking a store: a phrase and a regular expression mark the expected logs, the store
//! is read in batches of `(seq, id, text)`, the content hash follows the set of logs
//! and not their order, a store whose logs changed is refused, a mark set of one kind
//! is refused for the other, a store's mark set survives save and load with its
//! de-selection, and marking refuses what does not fit the memory limit.

use super::*;

#[test]
fn phrase_and_regex_mark_the_expected_logs_of_a_store() {
    let scratch = Scratch::new("phrase-regex");
    let (logs, _) = fixture();
    let store = store_named(&scratch, "s", &logs);

    let union = MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    };
    let set =
        MarkSet::mark_store("union", Label::Bad, union.clone(), &store, &mut budget()).unwrap();
    let expected = expected_ids(union);
    assert_eq!(expected.len(), 4);
    assert_eq!(set.ids(&budget()).unwrap(), expected);
    assert_eq!(set.count(), 4);
    assert!(set.positions().is_empty());
    let source = set.store().expect("a mark set of a store");
    assert_eq!(source.name, "s");
    assert_eq!(source.content_sha256, hash_of_ids(all_ids(&logs)));
    assert!(set.input().is_none());

    // Byte for byte, as on an input.
    let lower = MarkSet::mark_store(
        "lower",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "union select".into(),
        },
        &store,
        &mut budget(),
    )
    .unwrap();
    assert_eq!(lower.count(), 0);

    let drop = MarkQuery::Regex {
        pattern: DROP_TABLE_PATTERN.into(),
    };
    let expected = expected_ids(drop.clone());
    assert_eq!(expected.len(), 8);
    let set = MarkSet::mark_store("drop", Label::Bad, drop.clone(), &store, &mut budget()).unwrap();
    assert_eq!(set.ids(&budget()).unwrap(), expected);
    // In batches of seven rows the same.
    let small = MarkSet::mark_store(
        "drop",
        Label::Bad,
        drop,
        &store,
        &mut budget_with(None, Some(7)),
    )
    .unwrap();
    assert!(small.try_eq(&set).unwrap());
}

#[test]
fn the_store_is_read_in_batches_of_seq_id_and_text() {
    let scratch = Scratch::new("batches");
    let (logs, _) = fixture();
    let store = store_named(&scratch, "s", &logs);
    let mut budget = budget_with(None, Some(10));
    let held = budget.held_bytes();
    let mut seen: Vec<(i64, String, String)> = Vec::new();
    let mut sizes = Vec::new();
    store
        .text_batches(0, 0, &mut budget, &mut |batch: &DataFrame| {
            let names: Vec<String> = batch
                .get_column_names()
                .iter()
                .map(|name| name.to_string())
                .collect();
            assert_eq!(names, ["seq", "id", "text"]);
            sizes.push(batch.height());
            let seq = batch.column("seq").unwrap().i64().unwrap();
            let id = batch.column("id").unwrap().str().unwrap();
            let text = batch.column("text").unwrap().str().unwrap();
            for ((seq, id), text) in seq
                .into_no_null_iter()
                .zip(id.into_no_null_iter())
                .zip(text.into_no_null_iter())
            {
                seen.push((seq, id.to_string(), text.to_string()));
            }
            Ok(0)
        })
        .unwrap();
    assert_eq!(
        budget.held_bytes(),
        held,
        "the budget holds what it held before"
    );
    assert!(sizes.iter().all(|&size| size <= 10), "{sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 169);
    assert!(
        seen.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "in seq order"
    );
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    assert_eq!(
        seen.iter().map(|row| row.2.clone()).collect::<Vec<_>>(),
        texts,
        "in the order stored"
    );
    assert!(seen.iter().all(|(_, id, text)| *id == log_id(SOURCE, text)));
}

#[test]
fn the_content_hash_follows_the_set_of_logs_not_their_order() {
    let scratch = Scratch::new("hash");
    let (logs, _) = fixture();
    let forward = store_named(&scratch, "forward", &logs);
    let mut reversed: Vec<_> = logs.to_records();
    reversed.reverse();
    let backward = store_named(
        &scratch,
        "backward",
        &LogsFrame::from_records(&reversed).unwrap(),
    );
    let hash = forward.content_sha256(&mut budget()).unwrap();
    assert_eq!(hash, hash_of_ids(all_ids(&logs)));
    assert_eq!(backward.content_sha256(&mut budget()).unwrap(), hash);

    // The ids are read in the order of the unique index: no sort, nothing held.
    let connection = rusqlite::Connection::open(scratch.paths().store_path("forward")).unwrap();
    let mut plan = connection
        .prepare(&format!("EXPLAIN QUERY PLAN {CONTENT_HASH_SQL}"))
        .unwrap();
    let steps: Vec<String> = plan
        .query_map([], |row| row.get(3))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(
        steps.iter().all(|step| !step.contains("TEMP B-TREE")),
        "{steps:?}"
    );
    assert!(steps.iter().any(|step| step.contains("INDEX")), "{steps:?}");
}

#[test]
fn a_store_whose_logs_changed_is_refused() {
    let scratch = Scratch::new("changed");
    let (logs, _) = fixture();
    let mut store = store_named(&scratch, "s", &logs);
    let set = MarkSet::mark_store(
        "union",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &store,
        &mut budget(),
    )
    .unwrap();
    set.require_store(&store, &mut budget()).unwrap();
    let before = set.store().unwrap().content_sha256.clone();

    // One more log: the set of logs changed.
    let more = LogsFrame::from_records(&[l2d_core::LogRecord {
        text: "GET http://localhost:8080/tienda1/new.jsp".into(),
        label: Label::Good,
        group: None,
        first_position: 1,
        occurrences: 1,
    }])
    .unwrap();
    store
        .add_with(
            &rows(&more),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let error = set.require_store(&store, &mut budget()).unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("expected Refused, got {error:?}");
    };
    let now = store.content_sha256(&mut budget()).unwrap();
    assert_ne!(now, before);
    assert!(
        reason.contains(&before) && reason.contains(&now),
        "{reason}"
    );
    assert!(reason.contains("union"), "{reason}");
}

#[test]
fn a_mark_set_of_one_kind_is_refused_for_the_other() {
    let scratch = Scratch::new("kinds");
    let (logs, summary) = fixture();
    let store = store_named(&scratch, "s", &logs);
    let query = MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    };
    let of_store =
        MarkSet::mark_store("of-store", Label::Bad, query.clone(), &store, &mut budget()).unwrap();
    let of_input =
        MarkSet::mark("of-input", Label::Bad, query, &logs, &summary, &budget()).unwrap();

    let error = of_store.require_input(&summary, None).unwrap_err();
    assert!(
        matches!(&error, L2dError::Refused { reason } if reason.contains("store")),
        "{error:?}"
    );
    let error = of_input.require_store(&store, &mut budget()).unwrap_err();
    assert!(
        matches!(&error, L2dError::Refused { reason } if reason.contains("input")),
        "{error:?}"
    );
    // Positions name logs of an input, not of a store.
    let error = MarkSet::mark_store(
        "positions",
        Label::Bad,
        MarkQuery::Positions { positions: vec![1] },
        &store,
        &mut budget(),
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::InvalidInput { .. }), "{error:?}");
}

#[test]
fn a_mark_set_of_a_store_survives_save_and_load_with_its_deselection() {
    let scratch = Scratch::new("save-load");
    let (logs, _) = fixture();
    let store = store_named(&scratch, "s", &logs);
    let paths = scratch.paths();
    let mut set = MarkSet::mark_store(
        "drop",
        Label::Bad,
        MarkQuery::Regex {
            pattern: DROP_TABLE_PATTERN.into(),
        },
        &store,
        &mut budget(),
    )
    .unwrap();
    let first = set.ids(&budget()).unwrap()[0].clone();
    set.deselect_ids(std::slice::from_ref(&first), &budget())
        .unwrap();
    assert_eq!(
        set.deselected_ids(&budget()).unwrap(),
        std::slice::from_ref(&first)
    );
    assert_eq!(set.selected_count(), 7);
    assert_eq!(set.selected_ids().count(), 7);
    // An id that is not marked is refused; positions are not this set's.
    assert!(matches!(
        set.deselect_ids(&["0".repeat(64)], &budget()),
        Err(L2dError::InvalidInput { .. })
    ));
    assert!(matches!(
        set.deselect(&[1]),
        Err(L2dError::InvalidInput { .. })
    ));

    let saved = set.save(&paths, &budget()).unwrap();
    let loaded = MarkSet::load(&paths, "drop", &budget()).unwrap();
    assert!(loaded.try_eq(&set).unwrap());
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&saved).unwrap()).unwrap();
    assert_eq!(json["source"]["kind"], "store");
    assert_eq!(json["source"]["name"], "s");
    assert_eq!(json["count"], 8);
    assert_eq!(json["ids"].as_array().unwrap().len(), 8);
    assert_eq!(json["deselected_ids"][0], first.as_str());
    assert_eq!(json["positions"].as_array().unwrap().len(), 0);
    loaded.require_store(&store, &mut budget()).unwrap();
}

#[test]
fn marking_a_store_refuses_what_does_not_fit() {
    let scratch = Scratch::new("tight");
    let (logs, _) = fixture();
    let store = store_named(&scratch, "s", &logs);
    // The store's own search share and a little: the regex's share does not fit.
    let mut tight = budget_with(
        Some(l2d_core::memory::PROCESS_BASELINE_BYTES + SEARCH_FIXED_BYTES + MIB),
        None,
    );
    let error = MarkSet::mark_store(
        "drop",
        Label::Bad,
        MarkQuery::Regex {
            pattern: DROP_TABLE_PATTERN.into(),
        },
        &store,
        &mut tight,
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
    assert_eq!(tight.held_bytes(), 0, "nothing stays held after a refusal");
}
