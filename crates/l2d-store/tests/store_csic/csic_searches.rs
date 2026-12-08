//! Searches over HTTP CSIC 2010, measured on request (section Searching, whose banner
//! is in `searching`); one test, too long to share a file.

use super::*;

/// Whether a text is one the search under test has to return.
type Keep<'a> = Box<dyn Fn(&str) -> bool + 'a>;

/// Searches over the 25,608 distinct logs of HTTP CSIC 2010 with synthetic
/// 128-dimension vectors: time, memory against what was asked, and the nearest logs
/// against a brute-force computation.
#[test]
#[ignore = "CSIC measurement; run in release mode on request"]
fn csic_searches_measured() {
    let one = alone();
    let Some(logs) = csic("csic_searches_measured") else {
        return;
    };
    const SOURCE: &str = "data/csic-2010/csic_database.csv";
    const DIMENSION: u16 = 128;
    const STORED: u64 = 25_608;
    let width = usize::from(DIMENSION);
    let scratch = Scratch::new(&one, "csic-search");
    let paths = scratch.paths();
    let mut store = Store::create(
        &paths,
        "csic",
        VectorOrigin::without_release(&identity(DIMENSION)),
    )
    .unwrap();
    let mut budget =
        MemoryBudget::observe(&MemorySettings::default()).expect("the host has free memory");
    {
        let rows = rows_of(&logs, SOURCE, DIMENSION);
        store
            .add_with(
                &rows,
                VectorOrigin::without_release(&identity(DIMENSION)),
                &mut budget,
            )
            .expect("the logs are added");
    }
    let stored_vectors = vectors_of(&logs, DIMENSION);
    let stored_texts: Vec<String> = logs.records().map(|record| record.text).collect();
    drop(logs);
    assert!(one.sqlite_used() <= IDLE_BYTES);
    println!("CSIC 2010: {STORED} logs with {DIMENSION}-dimension vectors; {budget:?}");

    // Brute force in double precision: the distances of the ten nearest, in order.
    let reference = |query: &[f32], keep: &dyn Fn(&str) -> bool| -> Vec<f64> {
        let mut all: Vec<f64> = stored_vectors
            .chunks_exact(width)
            .zip(&stored_texts)
            .filter(|(_, text)| keep(text))
            .map(|(vector, _)| {
                vector
                    .iter()
                    .zip(query)
                    .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                    .sum()
            })
            .collect();
        all.sort_by(f64::total_cmp);
        all.truncate(10);
        all
    };
    let check = |found: &Nearest, query_index: usize, expected: &[f64]| {
        let distances: Vec<f32> = found
            .hits
            .column(DISTANCE)
            .unwrap()
            .f32()
            .unwrap()
            .iter()
            .flatten()
            .skip(query_index * 10)
            .take(10)
            .collect();
        assert_eq!(distances.len(), expected.len());
        for (got, want) in distances.iter().zip(expected) {
            assert!(
                (f64::from(*got) - want).abs() <= 1e-5,
                "distance {got}, reference {want}"
            );
        }
    };

    // One query at a time: a stored log's own vector (found at the distance 0) and
    // vectors of logs that are not stored.
    let queries = query_vectors(100, DIMENSION);
    let mut seconds = Vec::new();
    let mut worst = (0u64, 0u64);
    for index in 0..20 {
        let query = if index == 0 {
            &stored_vectors[7_000 * width..7_001 * width]
        } else {
            &queries[index * width..(index + 1) * width]
        };
        let started = Instant::now();
        let (found, taken) = measure(&one, || {
            store.nearest_with(
                query,
                VectorOrigin::without_release(&identity(DIMENSION)),
                10,
                &Filter::default(),
                &mut budget,
            )
        });
        seconds.push(started.elapsed().as_secs_f64());
        let found = found.expect("the nearest logs are found");
        if index == 0 {
            assert_nearest_within(
                "  one query, 10 nearest",
                &store,
                &Filter::default(),
                &found,
                STORED,
                &taken,
            );
            println!("  plan: {}", found.plan.as_ref().unwrap());
            let first = found
                .hits
                .column(TEXT)
                .unwrap()
                .str()
                .unwrap()
                .get(0)
                .unwrap();
            assert_eq!(first, stored_texts[7_000]);
        }
        assert_eq!(found.candidates, STORED);
        check(&found, 0, &reference(query, &|_| true));
        let asked = asked_by(&found, STORED);
        assert!(taken.sqlite_bytes <= SEARCH_FIXED_BYTES);
        assert!(taken.rust_bytes <= asked - SEARCH_FIXED_BYTES);
        worst = (
            worst.0.max(taken.sqlite_bytes),
            worst.1.max(taken.rust_bytes),
        );
        assert!(one.sqlite_used() <= IDLE_BYTES);
    }
    seconds.sort_by(f64::total_cmp);
    println!(
        "  one query per search, 20 searches: {:.1} ms at best, {:.1} ms median, {:.1} ms at \
         worst; SQLite heap peak {:.2} MiB, Rust heap peak {:.2} MiB at most",
        seconds[0] * 1e3,
        seconds[10] * 1e3,
        seconds[19] * 1e3,
        worst.0 as f64 / MIB,
        worst.1 as f64 / MIB
    );

    // A hundred queries in one pass over the store.
    let started = Instant::now();
    let (found, taken) = measure(&one, || {
        store.nearest_with(
            &queries,
            VectorOrigin::without_release(&identity(DIMENSION)),
            10,
            &Filter::default(),
            &mut budget,
        )
    });
    let elapsed = started.elapsed().as_secs_f64();
    let found = found.expect("the nearest logs are found");
    assert_eq!(found.hits.height(), 1_000);
    assert_nearest_within(
        "  100 queries in one search",
        &store,
        &Filter::default(),
        &found,
        STORED,
        &taken,
    );
    println!(
        "  100 queries in one search: {:.1} ms, {:.2} ms per query",
        elapsed * 1e3,
        elapsed * 10.0
    );
    for index in [0usize, 49, 99] {
        let query = &queries[index * width..(index + 1) * width];
        check(&found, index, &reference(query, &|_| true));
    }
    drop(found);

    // Small batches give the same hits.
    let mut small = MemoryBudget::observe(&MemorySettings {
        max_batch_rows: Some(1_024),
        ..MemorySettings::default()
    })
    .unwrap();
    let query = &queries[..3 * width];
    let whole = store
        .nearest_with(
            query,
            VectorOrigin::without_release(&identity(DIMENSION)),
            10,
            &Filter::default(),
            &mut budget,
        )
        .unwrap();
    let started = Instant::now();
    let (batched, taken) = measure(&one, || {
        store.nearest_with(
            query,
            VectorOrigin::without_release(&identity(DIMENSION)),
            10,
            &Filter::default(),
            &mut small,
        )
    });
    let elapsed = started.elapsed().as_secs_f64();
    let batched = batched.unwrap();
    assert_nearest_within(
        "  3 queries, batches of 1,024",
        &store,
        &Filter::default(),
        &batched,
        STORED,
        &taken,
    );
    println!("  3 queries, batches of 1,024: {:.1} ms", elapsed * 1e3);
    assert!(batched.hits.equals_missing(&whole.hits));
    drop((whole, batched));

    // Combined with a phrase and a label.
    for (what, filter, keep) in [
        (
            "  nearest among the logs with a phrase",
            phrase("anadir.jsp"),
            (&|text: &str| text.to_ascii_lowercase().contains("anadir.jsp"))
                as &dyn Fn(&str) -> bool,
        ),
        (
            "  nearest among the logs with a case-exact phrase",
            Filter {
                case_exact: true,
                ..phrase("B1=Entrar")
            },
            &|text: &str| text.contains("B1=Entrar"),
        ),
        (
            "  nearest among the logs with a short phrase (scan)",
            phrase("PW"),
            &|text: &str| text.to_ascii_lowercase().contains("pw"),
        ),
    ] {
        let query = &queries[..width];
        let started = Instant::now();
        let (found, taken) = measure(&one, || {
            store.nearest_with(
                query,
                VectorOrigin::without_release(&identity(DIMENSION)),
                10,
                &filter,
                &mut budget,
            )
        });
        let elapsed = started.elapsed().as_secs_f64();
        let found = found.expect("the nearest logs are found");
        assert_nearest_within(what, &store, &filter, &found, STORED, &taken);
        println!("{what}: {:.1} ms", elapsed * 1e3);
        let expected = stored_texts.iter().filter(|text| keep(text)).count();
        assert!(expected > 0, "{what}: the dataset has no such log");
        assert_eq!(found.candidates, expected as u64, "{what}");
        check(&found, 0, &reference(query, keep));
        assert!(one.sqlite_used() <= IDLE_BYTES);
    }

    // Text searches and exports.
    let longest = stored_texts.iter().max_by_key(|text| text.len()).unwrap();
    let bad = Filter {
        label: Some(Label::Bad),
        ..Filter::default()
    };
    let cases: Vec<(&str, Filter, Option<usize>, Keep<'_>)> = vec![
        (
            "  text search, a phrase through the index, first 100",
            phrase("anadir.jsp"),
            Some(100),
            Box::new(|text| text.to_ascii_lowercase().contains("anadir.jsp")),
        ),
        (
            "  text search, a phrase through the index, all",
            phrase("anadir.jsp"),
            Some(usize::MAX),
            Box::new(|text| text.to_ascii_lowercase().contains("anadir.jsp")),
        ),
        (
            "  text search, a rare phrase",
            phrase("drop+table"),
            Some(usize::MAX),
            Box::new(|text| text.to_ascii_lowercase().contains("drop+table")),
        ),
        (
            "  text search, case-exact",
            Filter {
                case_exact: true,
                ..phrase("B1=Entrar")
            },
            Some(usize::MAX),
            Box::new(|text| text.contains("B1=Entrar")),
        ),
        (
            "  text search, a short phrase by a scan",
            phrase("PW"),
            Some(usize::MAX),
            Box::new(|text| text.to_ascii_lowercase().contains("pw")),
        ),
        (
            "  text search, a short phrase by a scan, first 10",
            phrase("PW"),
            Some(10),
            Box::new(|text| text.to_ascii_lowercase().contains("pw")),
        ),
        (
            "  text search, a phrase no log holds",
            phrase("no log holds this"),
            Some(usize::MAX),
            Box::new(|_| false),
        ),
        (
            "  text search, the exact text of the longest log",
            Filter {
                equals: Some(longest.clone()),
                ..Filter::default()
            },
            Some(usize::MAX),
            Box::new(|text| text == longest),
        ),
        (
            "  export of all logs with their vectors",
            Filter::default(),
            None,
            Box::new(|_| true),
        ),
    ];
    for (what, filter, limit, keep) in &cases {
        let started = Instant::now();
        let frame = read_within(&one, what, &store, filter, *limit, &mut budget);
        // Counting and reading: the time of both passes and of the count before them.
        println!(
            "{what}: {:.1} ms with the count that the test makes first",
            started.elapsed().as_secs_f64() * 1e3
        );
        let started = Instant::now();
        let again = match limit {
            Some(limit) => store.text_search_with(filter, *limit, &mut budget),
            None => store.vectors_with(
                VectorOrigin::without_release(store.identity()),
                filter,
                &mut budget,
            ),
        }
        .unwrap();
        println!(
            "{what}: {:.1} ms for the search alone",
            started.elapsed().as_secs_f64() * 1e3
        );
        assert!(again.equals_missing(&frame));
        let expected: Vec<&String> = stored_texts
            .iter()
            .filter(|text| keep(text))
            .take(limit.unwrap_or(usize::MAX))
            .collect();
        let got: Vec<&str> = frame
            .column(TEXT)
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(got.len(), expected.len(), "{what}");
        assert!(got.iter().zip(&expected).all(|(a, b)| a == b), "{what}");
        assert!(one.sqlite_used() <= IDLE_BYTES);
    }
    let started = Instant::now();
    let frame = read_within(
        &one,
        "  export of the bad logs",
        &store,
        &bad,
        None,
        &mut budget,
    );
    println!(
        "  export of the bad logs: {:.1} ms with the count",
        started.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(frame.height(), 15_964);
    drop(frame);
    drop(store);
    assert_eq!(one.sqlite_used(), 0);
}
