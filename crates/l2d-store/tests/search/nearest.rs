//! Nearest (5.3, 5.4, 6.7): the exact nearest logs with their distances, checked
//! against a brute force here (helpers from section Helpers, whose banner is in
//! `main.rs`), ties in insertion order, and a text filter applied before the distance
//! ordering.

use super::*;

/// Stored logs as the brute-force search takes them: text and vector, in the order they
/// were stored.
type Candidates = Vec<(String, Vec<f32>)>;

/// Squared L2 in double precision: the reference for the distances.
fn reference_distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum()
}

/// The `k` nearest of `candidates` (text and vector, in insertion order) to `query` by
/// brute force: nearest first, earlier stored first among equals.
fn brute_force(candidates: &[(String, Vec<f32>)], query: &[f32], k: usize) -> Vec<(String, f64)> {
    let mut all: Vec<(usize, f64)> = candidates
        .iter()
        .enumerate()
        .map(|(index, (_, vector))| (index, reference_distance(vector, query)))
        .collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all.into_iter()
        .map(|(index, distance)| (candidates[index].0.clone(), distance))
        .collect()
}

fn with_vectors(logs: &LogsFrame) -> Vec<(String, Vec<f32>)> {
    logs.records()
        .map(|record| (record.text.clone(), unit_vector(&record.text)))
        .collect()
}

/// The hits of `query` are the `k` nearest of `candidates`, nearest first. Two logs
/// whose reference distances differ by less than the tolerance may come in either order.
fn assert_nearest(
    hits: &DataFrame,
    query_index: u32,
    candidates: &[(String, Vec<f32>)],
    query: &[f32],
    k: usize,
) {
    let expected = brute_force(candidates, query, k);
    let rows: Vec<usize> = queries(hits)
        .iter()
        .enumerate()
        .filter(|(_, q)| **q == query_index)
        .map(|(row, _)| row)
        .collect();
    assert_eq!(rows.len(), expected.len(), "query {query_index}");
    let all_texts = texts(hits);
    let all_distances = distances(hits);
    let mut seen = std::collections::HashSet::new();
    let mut previous = 0.0f32;
    for (row, (_, want)) in rows.iter().zip(&expected) {
        let text = &all_texts[*row];
        let got = all_distances[*row];
        assert!(seen.insert(text.clone()), "{text} is returned twice");
        assert!(got >= previous, "the distances of query {query_index} fall");
        previous = got;
        let vector = &candidates
            .iter()
            .find(|(candidate, _)| candidate == text)
            .unwrap_or_else(|| panic!("{text} is not a candidate"))
            .1;
        let own = reference_distance(vector, query);
        assert!(
            (f64::from(got) - own).abs() <= 1e-5,
            "query {query_index}, {text}: distance {got}, reference {own}"
        );
        assert!(
            (own - want).abs() <= 1e-5,
            "query {query_index}: {text} at {own} where the reference has {want}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// Nearest (5.3, 5.4, 5.6, 6.7)
// ---------------------------------------------------------------------------------------

/// The nearest stored logs of each query vector, with their squared L2 distances,
/// against a brute-force computation in double precision.
#[test]
fn nearest_returns_the_exact_nearest_logs_with_their_distances() {
    let scratch = Scratch::new("nearest");
    let logs = synthetic_logs(500);
    let store = store_of(&scratch, &logs, FILE);
    let candidates = with_vectors(&logs);

    let query_vectors = [
        unit_vector("a log that is not stored"),
        unit_vector("another one"),
        candidates[123].1.clone(),
    ];
    let flat: Vec<f32> = query_vectors.concat();
    let found = store
        .nearest(
            &flat,
            VectorOrigin::without_release(&identity()),
            7,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(**found.hits.schema(), hits_schema());
    assert_eq!(found.hits.height(), 21);
    assert_eq!((found.queries, found.candidates), (3, 500));
    assert_eq!(
        queries(&found.hits),
        [[0u32; 7], [1; 7], [2; 7]].concat(),
        "hits are grouped by query, in the order of the queries"
    );
    for (index, query) in query_vectors.iter().enumerate() {
        assert_nearest(&found.hits, index as u32, &candidates, query, 7);
    }
    // A stored vector is its own nearest neighbour, at the distance 0 exactly.
    assert_eq!(texts(&found.hits)[14], candidates[123].0);
    assert_eq!(distances(&found.hits)[14], 0.0);

    // The other columns are those of the stored rows (the group for requirement 6.7).
    let all = store.text_search(&Filter::default(), usize::MAX).unwrap();
    let all_ids = ids(&all);
    for (row, id) in ids(&found.hits).iter().enumerate() {
        let stored = all_ids.iter().position(|other| other == id).unwrap();
        for column in [TEXT, SOURCE, LABEL, GROUP] {
            assert_eq!(
                strings(&found.hits, column)[row],
                strings(&all, column)[stored],
                "{column} of hit {row}"
            );
        }
    }
    assert!(strings(&found.hits, GROUP).iter().all(Option::is_some));

    // More asked for than stored: every log, nearest first.
    let every = store
        .nearest(
            &query_vectors[0],
            VectorOrigin::without_release(&identity()),
            10_000,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(every.hits.height(), 500);
    assert_nearest(&every.hits, 0, &candidates, &query_vectors[0], 500);
    // Distances are far from unit length as well.
    let far: Vec<f32> = query_vectors[1].iter().map(|v| v * 1000.0).collect();
    let found = store
        .nearest(
            &far,
            VectorOrigin::without_release(&identity()),
            3,
            &Filter::default(),
        )
        .unwrap();
    let expected = brute_force(&candidates, &far, 3);
    assert_eq!(
        texts(&found.hits),
        expected
            .iter()
            .map(|(text, _)| text.clone())
            .collect::<Vec<_>>()
    );
    let got = distances(&found.hits);
    for (got, (_, want)) in got.iter().zip(&expected) {
        assert!(
            (f64::from(*got) - want).abs() <= want * 1e-5,
            "{got} {want}"
        );
    }
}

/// Equal distances: the log stored first comes first.
#[test]
fn among_equal_distances_the_log_stored_first_comes_first() {
    let scratch = Scratch::new("ties");
    let logs = plain(&[
        "far away", "tie c", "tie a", "nearer", "tie b", "tie d", "tie e",
    ]);
    let vector = |text: &str| -> Vec<f32> {
        let mut values = vec![0.0f32; usize::from(DIM)];
        match text {
            "far away" => values[0] = -1.0,
            "nearer" => values[0] = 0.9,
            // Five logs with one and the same vector.
            _ => values[1] = 1.0,
        }
        values
    };
    let mut store = Store::create(
        &scratch.paths(),
        "s",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    store
        .add_with(
            &rows_by(&logs, FILE, vector),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();

    let mut query = vec![0.0f32; usize::from(DIM)];
    query[0] = 1.0;
    let all = store
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            10,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(
        texts(&all.hits),
        [
            "nearer", "tie c", "tie a", "tie b", "tie d", "tie e", "far away"
        ]
    );
    let d = distances(&all.hits);
    assert!(d[1..6].iter().all(|distance| *distance == d[1]), "{d:?}");
    assert_eq!(d[6], 4.0);
    // The cut falls inside the tie: the first stored of the equals are kept.
    for (k, expected) in [
        (1, &["nearer"][..]),
        (2, &["nearer", "tie c"]),
        (3, &["nearer", "tie c", "tie a"]),
        (4, &["nearer", "tie c", "tie a", "tie b"]),
    ] {
        let found = store
            .nearest(
                &query,
                VectorOrigin::without_release(&identity()),
                k,
                &Filter::default(),
            )
            .unwrap();
        assert_eq!(texts(&found.hits), expected, "k = {k}");
    }
    // The same with one row per batch.
    let found = store
        .nearest_with(
            &query,
            VectorOrigin::without_release(&identity()),
            3,
            &Filter::default(),
            &mut budget_with(None, Some(1)),
        )
        .unwrap();
    assert_eq!(texts(&found.hits), ["nearer", "tie c", "tie a"]);
}

/// A text search and restrictions narrow the logs before the distances are ordered:
/// the nearest are the nearest of the matching logs, not the matching ones among the
/// nearest of all.
#[test]
fn a_text_filter_is_applied_before_the_distance_ordering() {
    let scratch = Scratch::new("combined");
    let (store, logs) = two_sources(&scratch);
    let query = unit_vector("the log searched for");

    let matching = |keep: &dyn Fn(&LogRecord) -> bool| -> Vec<(String, Vec<f32>)> {
        logs.records()
            .filter(|record| keep(record))
            .map(|record| (record.text.clone(), unit_vector(&record.text)))
            .collect()
    };
    let cases: Vec<(Filter, Candidates)> = vec![
        (
            Filter {
                source: Some("first.log".to_string()),
                ..contains(&["id=1"])
            },
            matching(&|record| record.text.contains("id=1")),
        ),
        (
            Filter {
                source: Some("first.log".to_string()),
                label: Some(Label::Bad),
                ..contains(&["ID=1"])
            },
            matching(&|record| record.text.contains("id=1") && record.label == Label::Bad),
        ),
        (
            Filter {
                source: Some("second.log".to_string()),
                case_exact: true,
                ..contains(&["=4", "value"])
            },
            matching(&|record| record.text.contains("=4")),
        ),
        (
            Filter {
                source: Some("first.log".to_string()),
                case_exact: true,
                ..contains(&["ID=1"])
            },
            Vec::new(),
        ),
    ];
    for (filter, candidates) in &cases {
        for k in [1, 3, 100] {
            let found = store
                .nearest(
                    &query,
                    VectorOrigin::without_release(&identity()),
                    k,
                    filter,
                )
                .unwrap();
            assert_eq!(found.candidates, candidates.len() as u64, "{filter:?}");
            assert_nearest(&found.hits, 0, candidates, &query, k);
        }
    }
    // The filter matters: the nearest of all logs is not among the matching ones.
    let (filter, candidates) = &cases[0];
    assert!(candidates.len() > 3 && candidates.len() < 60);
    let unfiltered = store
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            1,
            &Filter::default(),
        )
        .unwrap();
    let filtered = store
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            1,
            filter,
        )
        .unwrap();
    assert_ne!(texts(&unfiltered.hits), texts(&filtered.hits));

    // Without a source the same text of both sources is two logs, at one distance:
    // the one stored first comes first.
    let found = store
        .nearest(
            &query,
            VectorOrigin::without_release(&identity()),
            2,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(
        strings(&found.hits, SOURCE),
        [
            Some("first.log".to_string()),
            Some("second.log".to_string())
        ]
    );
    assert_eq!(distances(&found.hits)[0], distances(&found.hits)[1]);
}
