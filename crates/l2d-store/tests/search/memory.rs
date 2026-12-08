//! Memory (requirement 12): the results do not depend on the batch size, a search that
//! does not fit the memory limit is refused before loading, and searching leaves the
//! store as it was.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory (requirement 12)
// ---------------------------------------------------------------------------------------

/// Requirement 12.6: the hits are the same whatever the batch size, to the last bit of
/// every distance, and the plan reports the batches used.
#[test]
fn the_results_do_not_depend_on_the_batch_size() {
    let scratch = Scratch::new("batches");
    let logs = synthetic_logs(2_500);
    let store = store_of(&scratch, &logs, FILE);
    let flat: Vec<f32> = ["one", "two", "three", "four"]
        .iter()
        .flat_map(|text| unit_vector(text))
        .collect();
    let filter = contains(&["id=1"]);

    let run = |batch_rows: Option<u64>, filter: &Filter| {
        store
            .nearest_with(
                &flat,
                VectorOrigin::without_release(&identity()),
                9,
                filter,
                &mut budget_with(None, batch_rows),
            )
            .unwrap()
    };
    let reference = run(None, &Filter::default());
    assert_eq!(reference.hits.height(), 36);
    assert_eq!(reference.plan.as_ref().unwrap().max_rows_used, 65_536);
    let filtered = run(None, &filter);
    for batch_rows in [1u64, 7, 1_000, 1_024, 2_499, 2_500, 4_096] {
        let found = run(Some(batch_rows), &Filter::default());
        assert!(
            found.hits.equals_missing(&reference.hits),
            "batches of {batch_rows} rows give other hits"
        );
        let bits = |frame: &DataFrame| -> Vec<u32> {
            distances(frame).iter().map(|d| d.to_bits()).collect()
        };
        assert_eq!(bits(&found.hits), bits(&reference.hits));
        assert_eq!(found.candidates, 2_500);
        let plan = found.plan.as_ref().unwrap();
        assert_eq!(plan.max_rows_used, batch_rows);
        assert!(plan.overridden);
        assert!(
            run(Some(batch_rows), &filter)
                .hits
                .equals_missing(&filtered.hits)
        );
    }

    // Reading rows back does not depend on the budget either.
    let all = store
        .vectors(
            VectorOrigin::without_release(&identity()),
            &Filter::default(),
        )
        .unwrap();
    let small = store
        .vectors_with(
            VectorOrigin::without_release(&identity()),
            &Filter::default(),
            &mut budget_with(Some(64 * MIB), Some(3)),
        )
        .unwrap();
    assert!(small.equals_missing(&all));
}

/// Requirements 12.4, 12.5 and 12.9: a search holds its own share of the limit on top
/// of what the caller holds, is refused before it loads anything when that or the rows
/// to read do not fit, and hands the budget back as it was.
#[test]
fn a_search_that_does_not_fit_the_memory_limit_is_refused_before_loading() {
    let scratch = Scratch::new("memory");
    let logs = synthetic_logs(6_000);
    let store = store_of(&scratch, &logs, FILE);
    let query = unit_vector("q");

    // Under the fixed share nothing is read at all.
    let mut tight = budget_with(Some(32 * MIB + SEARCH_FIXED_BYTES - 1), None);
    let left = tight.left_bytes();
    for reason in [
        refusal(
            store
                .text_search_with(&Filter::default(), 10, &mut tight)
                .unwrap_err(),
        ),
        refusal(
            store
                .vectors_with(
                    VectorOrigin::without_release(&identity()),
                    &Filter::default(),
                    &mut tight,
                )
                .unwrap_err(),
        ),
        refusal(
            store
                .nearest_with(
                    &query,
                    VectorOrigin::without_release(&identity()),
                    3,
                    &Filter::default(),
                    &mut tight,
                )
                .unwrap_err(),
        ),
    ] {
        assert!(
            reason.contains(&SEARCH_FIXED_BYTES.to_string())
                && reason.contains(&left.to_string())
                && reason.contains(&(32 * MIB + SEARCH_FIXED_BYTES - 1).to_string()),
            "{reason}"
        );
    }
    assert_eq!(tight.left_bytes(), left);

    // The export needs every matching row at once: refused with the estimate and the
    // limit when it does not fit, done when it does.
    let room = 2 * MIB;
    let mut small = budget_with(Some(32 * MIB + SEARCH_FIXED_BYTES + room), None);
    let reason = refusal(
        store
            .vectors_with(
                VectorOrigin::without_release(&identity()),
                &Filter::default(),
                &mut small,
            )
            .unwrap_err(),
    );
    assert!(
        reason.contains("6000") && reason.contains("whole") && reason.contains("limit"),
        "{reason}"
    );
    assert_eq!(small.left_bytes(), SEARCH_FIXED_BYTES + room);
    // A narrower search fits the same limit (it holds its share for the phrase as
    // well), and so does a limit on the rows.
    let narrow = contains(&["id=29"]);
    let explained = store.explain(&narrow).unwrap();
    let longest = store.longest_text_bytes().unwrap();
    assert_eq!(
        longest,
        logs.records()
            .map(|record| record.text.len())
            .max()
            .unwrap() as u64
    );
    assert_eq!(explained.index_pieces, ["id=2", "d=29"]);
    assert_eq!(explained.longest_text_bytes, longest);
    // The fixed share, the texts read one at a time with the lower-case copy of the
    // phrase (5 bytes), and the eight characters given to the text index.
    let reading = TEXT_READ_FACTOR * longest + 5;
    assert_eq!(TEXT_READ_FACTOR, 3);
    let phrase_share = reading + 8 * PHRASE_BYTE_BYTES + INDEX_TEXT_FACTOR * 8 * longest;
    assert_eq!(explained.held_bytes, SEARCH_FIXED_BYTES + phrase_share);
    assert_eq!(
        store.explain(&Filter::default()).unwrap().held_bytes,
        SEARCH_FIXED_BYTES
    );
    let few = store
        .vectors_with(
            VectorOrigin::without_release(&identity()),
            &narrow,
            &mut small,
        )
        .unwrap();
    assert_eq!(few.height(), 111);
    let counted = store
        .matching_with(&narrow, usize::MAX, &mut small)
        .unwrap();
    assert_eq!(counted.rows, 111);
    assert!(counted.read_bytes >= few.estimated_size() as u64);
    assert!(counted.read_bytes < room - phrase_share);
    assert_eq!(
        store
            .text_search_with(&Filter::default(), 100, &mut small)
            .unwrap()
            .height(),
        100
    );
    let reason = refusal(
        store
            .text_search_with(&Filter::default(), 5_900, &mut small)
            .unwrap_err(),
    );
    assert!(reason.contains("5900"), "{reason}");
    assert_eq!(small.left_bytes(), SEARCH_FIXED_BYTES + room);

    // What the caller holds counts: the same limit, with a frame held, refuses.
    let mut holding = budget_with(Some(32 * MIB + SEARCH_FIXED_BYTES + room), None);
    holding.hold(room);
    assert!(holding.left_bytes() >= SEARCH_FIXED_BYTES);
    let reason = refusal(
        store
            .vectors_with(
                VectorOrigin::without_release(&identity()),
                &narrow,
                &mut holding,
            )
            .unwrap_err(),
    );
    for figure in [
        explained.held_bytes,
        SEARCH_FIXED_BYTES,
        longest,
        reading,
        8 * PHRASE_BYTE_BYTES + INDEX_TEXT_FACTOR * 8 * longest,
        32 * MIB + SEARCH_FIXED_BYTES + room,
    ] {
        assert!(
            reason.contains(&figure.to_string()),
            "{reason} lacks {figure}"
        );
    }
    // One byte short of the share is refused, the share itself is enough to count.
    let exactly = |bytes: u64| budget_with(Some(32 * MIB + bytes), None);
    refusal(
        store
            .matching_with(&narrow, usize::MAX, &mut exactly(explained.held_bytes - 1))
            .unwrap_err(),
    );
    assert_eq!(
        store
            .matching_with(&narrow, usize::MAX, &mut exactly(explained.held_bytes))
            .unwrap()
            .rows,
        111
    );
    refusal(
        store
            .vectors_with(
                VectorOrigin::without_release(&identity()),
                &Filter::default(),
                &mut holding,
            )
            .unwrap_err(),
    );
    assert_eq!(holding.left_bytes(), SEARCH_FIXED_BYTES);

    // The nearest search reads the vectors in batches and holds its best hits: with
    // many queries and many hits each, those do not fit.
    let many: Vec<f32> = (0..100).flat_map(|_| query.clone()).collect();
    let reason = refusal(
        store
            .nearest_with(
                &many,
                VectorOrigin::without_release(&identity()),
                3_000,
                &Filter::default(),
                &mut small,
            )
            .unwrap_err(),
    );
    assert!(
        reason.contains("100") && reason.contains("3000"),
        "{reason}"
    );
    let found = store
        .nearest_with(
            &many,
            VectorOrigin::without_release(&identity()),
            2,
            &Filter::default(),
            &mut small,
        )
        .unwrap();
    assert_eq!(found.hits.height(), 200);
    assert!(found.held_bytes >= SEARCH_FIXED_BYTES);
    assert_eq!(small.left_bytes(), SEARCH_FIXED_BYTES + room);
    assert_eq!(
        found.plan.unwrap().limit_bytes,
        32 * MIB + SEARCH_FIXED_BYTES + room
    );

    // Asking for no hit, or with no query, reads nothing and asks nothing of the
    // budget: it is answered even when nothing is left.
    holding.hold(holding.usable_bytes());
    assert_eq!(holding.left_bytes(), 0);
    for (queries, k) in [(&query[..], 0usize), (&[][..], 5)] {
        let found = store
            .nearest_with(
                queries,
                VectorOrigin::without_release(&identity()),
                k,
                &Filter::default(),
                &mut holding,
            )
            .expect("nothing is read, so nothing is refused");
        assert_eq!((found.hits.height(), found.candidates), (0, 0));
        assert_eq!((found.held_bytes, found.hits_bytes), (0, 0));
        assert!(found.plan.is_none());
    }
    refusal(
        store
            .nearest_with(
                &query,
                VectorOrigin::without_release(&identity()),
                1,
                &Filter::default(),
                &mut holding,
            )
            .unwrap_err(),
    );
}

/// Searching changes nothing: the file is the same byte for byte afterwards, and a
/// store that was searched takes adds as before.
#[test]
fn searching_leaves_the_store_as_it_was() {
    let scratch = Scratch::new("unchanged");
    let logs = synthetic_logs(200);
    let mut store = store_of(&scratch, &logs, FILE);
    let path = scratch.paths().store_path("s");
    let before = std::fs::read(&path).unwrap();

    let query = unit_vector("q");
    store
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            5,
            &contains(&["id=1"]),
        )
        .unwrap();
    store.text_search(&contains(&["=1"]), 10).unwrap();
    store
        .vectors(
            VectorOrigin::without_release(&identity()),
            &Filter::default(),
        )
        .unwrap();
    store.explain(&contains(&["id=1"])).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(
        std::fs::read_dir(scratch.paths().stores_dir())
            .unwrap()
            .count(),
        1
    );

    let report = store
        .add_with(
            &rows(&logs, "b.log"),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(report.added, 200);
    assert_eq!(
        store
            .vectors(
                VectorOrigin::without_release(&identity()),
                &Filter::default()
            )
            .unwrap()
            .height(),
        400
    );
    drop(store);
    assert_fts_consistent(&path);
}
