//! Where the dataset is located (10.4, 10.5), and the real dataset (untracked) with its
//! known totals, checked against a plain row-by-row pass.

use super::*;

// --- Location (10.4, 10.5) ----------------------------------------------------------------

#[test]
fn dataset_is_located_under_the_data_directory_or_at_the_supplied_path() {
    let scratch = Scratch::new("locate");
    let paths = ProjectPaths::new(&scratch.dir);
    let default_location = scratch
        .dir
        .join("data")
        .join("csic-2010")
        .join(CSIC2010_FILE_NAME);

    match Csic2010Adapter::locate(&paths, None).unwrap_err() {
        L2dError::Missing { item, expected_at } => {
            assert!(item.contains("CSIC 2010"), "{item}");
            assert_eq!(expected_at, default_location);
        }
        other => panic!("expected Missing, got {other:?}"),
    }

    std::fs::create_dir_all(default_location.parent().unwrap()).unwrap();
    std::fs::write(&default_location, excerpt()).unwrap();
    assert_eq!(
        Csic2010Adapter::locate(&paths, None).unwrap(),
        default_location
    );

    // A supplied file is used as given; a supplied directory is searched for the file.
    let elsewhere = scratch.file("copy.csv", &excerpt());
    assert_eq!(
        Csic2010Adapter::locate(&paths, Some(&elsewhere)).unwrap(),
        elsewhere
    );
    assert_eq!(
        Csic2010Adapter::locate(&paths, Some(default_location.parent().unwrap())).unwrap(),
        default_location
    );

    let absent = scratch.dir.join("absent.csv");
    match Csic2010Adapter::locate(&paths, Some(&absent)).unwrap_err() {
        L2dError::Missing { expected_at, .. } => assert_eq!(expected_at, absent),
        other => panic!("expected Missing, got {other:?}"),
    }
    match Csic2010Adapter::new().read(&absent).unwrap_err() {
        L2dError::Missing { expected_at, .. } => assert_eq!(expected_at, absent),
        other => panic!("expected Missing, got {other:?}"),
    }
}

// --- The real dataset (untracked): known totals -------------------------------------------

#[test]
fn real_dataset_has_the_known_totals() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let path = match Csic2010Adapter::locate(&ProjectPaths::new(root), None) {
        Ok(path) => path,
        Err(error @ L2dError::Missing { .. }) => {
            eprintln!("SKIPPED real_dataset_has_the_known_totals: {error}");
            return;
        }
        Err(other) => panic!("locating the dataset failed: {other:?}"),
    };

    let started = std::time::Instant::now();
    let (logs, summary, counts) = Csic2010Adapter::new().read_counted(&path).unwrap();
    let elapsed = started.elapsed();
    let records = logs.to_records();

    // Before deduplication. A swallowed row (unbalanced quote) would lower the total.
    assert_eq!(summary.records, 61_065);
    assert_eq!(
        counts,
        Csic2010Counts {
            good: 36_000,
            bad: 25_065
        }
    );
    // No row skipped: among other things, the classification column agrees with the
    // first column (`Normal` / `Anomalous`) on every row.
    assert!(summary.skipped.is_empty(), "{:?}", summary.skipped.first());
    assert_postconditions(&records, &summary);

    // Per group: (holds a good text, holds a bad text).
    let mut groups: HashMap<&str, (bool, bool)> = HashMap::new();
    for record in &records {
        let group = record.group.as_deref().expect("every record has a group");
        let split = split_routing(&record.text);
        assert_eq!(group, group_key(split.routing), "{}", record.text);
        assert!(!group.contains('?') && !group.contains("://") && !group.contains('\n'));
        assert!(group.starts_with('/'), "the key is the path alone: {group}");
        assert!(!record.text.ends_with(" HTTP/1.1"), "{}", record.text);
        let seen = groups.entry(group).or_default();
        seen.0 |= record.label == Label::Good;
        seen.1 |= record.label == Label::Bad;
    }
    let label = |label: Label| records.iter().filter(|r| r.label == label).count();
    let mixed_groups = groups.values().filter(|seen| seen.0 && seen.1).count();

    assert_eq!(summary.distinct_texts, 25_608);
    assert_eq!(
        summary.content_sha256,
        "c420f0bc0464376de75b6c419a0ac226fe69fe12c8ac4908843273721e44e637"
    );
    // Group key = URL path alone: GET and POST copies of an endpoint share one group.
    assert_eq!(groups.len(), 1_632);
    assert_eq!(mixed_groups, 8, "groups holding both labels");

    eprintln!(
        "CSIC 2010: {} records ({} good, {} bad) before dedup; {} distinct texts \
         ({} good, {} bad, {} conflicting); {} path groups, {} with both labels; sha256 {}; \
         read in {:.2?}",
        summary.records,
        counts.good,
        counts.bad,
        summary.distinct_texts,
        label(Label::Good),
        label(Label::Bad),
        summary.label_conflicts,
        groups.len(),
        mixed_groups,
        summary.content_sha256,
        elapsed,
    );
    assert_eq!(label(Label::Unknown) as u64, summary.label_conflicts);

    // Repeatable: a second read gives an equal frame (row order and values), summary
    // and counts, whatever Polars' threads did.
    let (again, summary_again, counts_again) = Csic2010Adapter::new().read_counted(&path).unwrap();
    assert_eq!(again, logs);
    assert_eq!(summary_again, summary);
    assert_eq!(counts_again, counts);

    // Row for row what a plain pass without Polars gives: same texts in the same
    // order, same labels, groups, first positions and occurrence counts.
    let reference = reference_records(&std::fs::read(&path).unwrap());
    assert_eq!(records.len(), reference.len());
    for (record, expected) in records.iter().zip(&reference) {
        assert_eq!(record, expected);
    }
}

/// The records a plain row-by-row pass over the real file gives: the `csv` crate for
/// the fields and a hash map for the deduplication. Independent of Polars and of the
/// adapter code. Panics on a row it cannot read.
fn reference_records(bytes: &[u8]) -> Vec<LogRecord> {
    let mut reader = csv::ReaderBuilder::new().from_reader(bytes);
    let headers = reader.headers().unwrap().clone();
    let at = |name: &str| headers.iter().position(|header| header == name).unwrap();
    let (method_at, url_at, body_at, class_at) =
        (at("Method"), at("URL"), at("content"), at("classification"));

    let mut index: HashMap<String, usize> = HashMap::new();
    let mut seen: Vec<(bool, bool)> = Vec::new();
    let mut records: Vec<LogRecord> = Vec::new();
    for (row_index, row) in reader.records().enumerate() {
        let row = row.unwrap();
        let url = row[url_at].trim().strip_suffix(" HTTP/1.1").unwrap();
        let (method, body) = (row[method_at].trim(), &row[body_at]);
        let text = if body.is_empty() {
            format!("{method} {url}")
        } else {
            format!("{method} {url}\n{body}")
        };
        let good = match row[class_at].trim() {
            "0" => true,
            "1" => false,
            other => panic!("classification {other:?}"),
        };
        let at = *index.entry(text.clone()).or_insert_with(|| {
            // The path starts at the first slash after the host; a URL such as
            // `http://localhost:8080.old` has none and gets the path `/`.
            let target = url.strip_prefix("http://").unwrap();
            let target = target.split('?').next().unwrap();
            let path = target.find('/').map_or("/", |slash| &target[slash..]);
            records.push(LogRecord {
                text,
                label: Label::Unknown,
                group: Some(path.to_string()),
                first_position: row_index as u64 + 1,
                occurrences: 0,
            });
            seen.push((false, false));
            records.len() - 1
        });
        records[at].occurrences += 1;
        seen[at].0 |= good;
        seen[at].1 |= !good;
    }
    for (record, seen) in records.iter_mut().zip(seen) {
        record.label = match seen {
            (true, false) => Label::Good,
            (false, true) => Label::Bad,
            _ => Label::Unknown,
        };
    }
    records
}
