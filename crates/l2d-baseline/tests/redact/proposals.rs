//! Sections Candidate fragments and Proposals, with their banners, and with `split`,
//! `count_containing` and `record_position`, which these tests only reach: fragments
//! are tokens and path suffixes; on the fixture the host and the endpoint paths are
//! proposed; the proposals are exactly the fragments that qualify.

use super::*;

/// The texts of the marked and of the unmarked logs of `logs`.
fn split(set: &MarkSet, logs: &LogsFrame) -> (Vec<String>, Vec<String>) {
    let mut marked = Vec::new();
    let mut unmarked = Vec::new();
    for record in logs.records() {
        let position = record_position(logs, &record.text);
        if set.is_selected(position) {
            marked.push(record.text);
        } else {
            unmarked.push(record.text);
        }
    }
    (marked, unmarked)
}

fn record_position(logs: &LogsFrame, text: &str) -> u64 {
    let frame = logs.frame();
    let texts = frame.column(LogsFrame::TEXT).unwrap().str().unwrap();
    let positions = frame
        .column(LogsFrame::FIRST_POSITION)
        .unwrap()
        .u64()
        .unwrap();
    texts
        .into_no_null_iter()
        .zip(positions.into_no_null_iter())
        .find(|(candidate, _)| *candidate == text)
        .map(|(_, position)| position)
        .unwrap()
}

fn count_containing(texts: &[String], fragment: &str) -> u64 {
    texts.iter().filter(|text| text.contains(fragment)).count() as u64
}

// ---------------------------------------------------------------------------------------
// Candidate fragments
// ---------------------------------------------------------------------------------------

#[test]
fn candidate_fragments_are_tokens_and_path_suffixes() {
    let settings = RedactionSettings::default();
    let text = "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=7&nombre=Cava+Brut\
                &B1=Anadir+al+carrito -- ..";
    let fragments = candidate_fragments(text, &settings);
    // Sorted, without repeats.
    assert!(fragments.windows(2).all(|pair| pair[0] < pair[1]));
    for expected in [
        "GET",
        "http:",
        HOST,
        "tienda1",
        "publico",
        "anadir.jsp",
        ANADIR,
        "/publico/anadir.jsp",
        "/anadir.jsp",
        "id",
        "7",
        "nombre",
        "Cava+Brut",
        "B1",
        "Anadir+al+carrito",
    ] {
        assert!(
            fragments.contains(&expected),
            "{expected} missing from {fragments:?}"
        );
    }
    // No whole URL, no fragment that starts at the `//` of the scheme, nothing without a
    // letter or digit.
    for absent in [
        "http://localhost:8080/tienda1/publico/anadir.jsp",
        "//localhost:8080/tienda1/publico/anadir.jsp",
        "/localhost:8080/tienda1/publico/anadir.jsp",
        "--",
        "..",
        "id=7",
    ] {
        assert!(!fragments.contains(&absent), "{absent} in {fragments:?}");
    }
    assert_eq!(FragmentKind::of(ANADIR), FragmentKind::Path);
    assert_eq!(FragmentKind::of(HOST), FragmentKind::Token);

    // The bounds: longer fragments are left out, and only the first fragments of a log
    // in text order are taken.
    let short = RedactionSettings {
        max_fragment_bytes: 10,
        ..RedactionSettings::default()
    };
    let fragments = candidate_fragments(text, &short);
    assert!(fragments.iter().all(|fragment| fragment.len() <= 10));
    assert!(!fragments.contains(&ANADIR));
    assert!(fragments.contains(&"anadir.jsp"));
    let few = RedactionSettings {
        max_fragments_per_log: 3,
        ..RedactionSettings::default()
    };
    assert_eq!(candidate_fragments(text, &few), ["GET", "http:", HOST]);
    // Repeats count once; a multi-byte character stays inside its token.
    assert_eq!(candidate_fragments("ñu=ñu&ñu", &settings), ["ñu"]);
    assert!(candidate_fragments("", &settings).is_empty());
}

// ---------------------------------------------------------------------------------------
// Proposals
// ---------------------------------------------------------------------------------------

#[test]
fn on_the_fixture_the_url_path_and_host_are_proposed_and_a_payload_token_is_not() {
    for pattern in [SQL_INJECTION, DROP_TABLE] {
        let (set, logs, summary, mut budget) = mark_fixture(pattern);
        let (marked, unmarked) = split(&set, &logs);
        assert_eq!(marked.len() as u64, set.selected_count());
        let held = budget.held_bytes();
        let proposals = propose_file(
            &set,
            &logs,
            &summary,
            &mut budget,
            &RedactionSettings::default(),
        );
        // The budget holds afterwards what it held before.
        assert_eq!(budget.held_bytes(), held);
        assert_eq!(proposals.marked_logs, marked.len() as u64);
        assert_eq!(proposals.unmarked_logs, unmarked.len() as u64);
        assert_eq!(proposals.marked_logs + proposals.unmarked_logs, 169);
        assert!(proposals.min_marked >= MIN_LOGS);
        assert!(proposals.min_unmarked >= MIN_LOGS);

        // The host: in every log.
        let host = proposals.get(HOST).expect("the host is proposed");
        assert_eq!(host.kind, FragmentKind::Token);
        assert_eq!(
            (host.marked, host.unmarked),
            (marked.len() as u64, unmarked.len() as u64)
        );
        // The URL paths of the endpoints the marked logs went to, each with its counts.
        let mut endpoints = 0;
        for path in [
            ANADIR,
            "/tienda1/publico/registro.jsp",
            "/tienda1/publico/buscar.jsp",
            "/tienda1/publico/caracteristicas.jsp",
            "/tienda1/publico/autenticar.jsp",
            "/tienda1/index.jsp",
            "/tienda1/miembros/editar.jsp",
        ] {
            let counts = (
                count_containing(&marked, path),
                count_containing(&unmarked, path),
            );
            let qualifies = counts.0 >= proposals.min_marked && counts.1 >= proposals.min_unmarked;
            match proposals.get(path) {
                Some(proposal) => {
                    assert!(qualifies, "{path} {counts:?} {proposals:?}");
                    assert_eq!(proposal.kind, FragmentKind::Path);
                    assert_eq!((proposal.marked, proposal.unmarked), counts, "{path}");
                    endpoints += 1;
                }
                None => assert!(!qualifies, "{path} {counts:?} is not proposed"),
            }
        }
        // Both mark sets have two or more logs on `anadir.jsp` (and one each on most
        // other endpoints, which does not recur).
        assert!(endpoints >= 1, "{pattern}: {:?}", table(&proposals));
        assert!(proposals.get(ANADIR).is_some(), "{pattern}");
        // Payload tokens of the attack are frequent among the marked logs only.
        for proposal in &proposals.proposals {
            let upper = proposal.fragment.to_uppercase();
            for payload in ["UNION", "SELECT", "DROP", "TABLE"] {
                assert!(
                    !upper.contains(payload),
                    "{pattern}: payload token proposed: {proposal:?}"
                );
            }
            assert!(proposal.marked >= proposals.min_marked);
            assert!(proposal.unmarked >= proposals.min_unmarked);
        }
        // In order: most marked logs first, then most unmarked, then the longer fragment.
        assert!(proposals.proposals.windows(2).all(|pair| {
            (pair[1].marked, pair[1].unmarked, pair[1].fragment.len())
                <= (pair[0].marked, pair[0].unmarked, pair[0].fragment.len())
        }));
    }
}

#[test]
fn proposals_name_the_exact_counts_of_every_fragment_that_qualifies() {
    // Every candidate fragment counted by brute force over the logs: the proposals are
    // exactly those that reach both thresholds, with these counts.
    let (set, logs, summary, mut budget) = mark_fixture(SQL_INJECTION);
    let settings = RedactionSettings::default();
    let proposals = propose_file(&set, &logs, &summary, &mut budget, &settings);
    let (marked, unmarked) = split(&set, &logs);
    let mut counts: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for text in &marked {
        for fragment in candidate_fragments(text, &settings) {
            counts.entry(fragment.to_string()).or_default().0 += 1;
        }
    }
    for text in &unmarked {
        for fragment in candidate_fragments(text, &settings) {
            counts.entry(fragment.to_string()).or_default().1 += 1;
        }
    }
    let min_marked = MIN_LOGS.max((settings.min_marked_share * marked.len() as f64).ceil() as u64);
    let min_unmarked =
        MIN_LOGS.max((settings.min_unmarked_share * unmarked.len() as f64).ceil() as u64);
    assert_eq!(proposals.min_marked, min_marked);
    assert_eq!(proposals.min_unmarked, min_unmarked);
    let mut expected: Vec<(String, u64, u64)> = counts
        .into_iter()
        .filter(|(_, (m, u))| *m >= min_marked && *u >= min_unmarked)
        .map(|(fragment, (m, u))| (fragment, m, u))
        .collect();
    expected.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(b.2.cmp(&a.2))
            .then(b.0.len().cmp(&a.0.len()))
            .then(a.0.cmp(&b.0))
    });
    assert_eq!(table(&proposals), expected);
    assert!(!expected.is_empty());
}

#[test]
fn proposals_are_the_same_whatever_the_batch_size_and_the_entries_read_at_once() {
    let scratch = Scratch::new("batches");
    let lines = fixture_lines();
    assert_eq!(lines.len(), 200);
    let first = vec!["GET http://other.example/x?y=1".to_string()];
    let path = scratch.archive(
        "fixture.zip",
        &[("logs/first.log", &first), ("logs/fixture.log", &lines)],
    );
    let mut reference: Option<Vec<(String, u64, u64)>> = None;
    for max_batch_rows in [None, Some(7)] {
        for entries_at_once in [Some(1), Some(2)] {
            let settings = ZipInputSettings {
                entries: vec!["logs/*.log".into()],
                entries_at_once,
                ..ZipInputSettings::default()
            };
            let memory = MemorySettings {
                max_batch_rows,
                ..MemorySettings::default()
            };
            let mut budget = MemoryBudget::observe_with(&memory, || Ok(8 * GIB)).unwrap();
            let (set, _) = MarkSet::mark_archive(
                "attacks",
                Label::Bad,
                MarkQuery::Regex {
                    pattern: SQL_INJECTION.into(),
                },
                &path,
                &settings,
                &mut budget,
            )
            .unwrap();
            let held = budget.held_bytes();
            let proposals = propose_redactions(
                &set,
                RedactionInput::Archive {
                    path: &path,
                    settings: &settings,
                },
                &RedactionSettings::default(),
                &mut budget,
            )
            .unwrap();
            assert_eq!(budget.held_bytes(), held);
            assert!(proposals.get(HOST).is_some());
            assert!(proposals.get(ANADIR).is_some());
            assert!(proposals.archive.is_some());
            let got = table(&proposals);
            match &reference {
                None => reference = Some(got),
                Some(reference) => assert_eq!(
                    &got, reference,
                    "batch rows {max_batch_rows:?}, {entries_at_once:?} at once"
                ),
            }
        }
    }
    // The archive's logs are its distinct lines: the marked ones are the file's, the
    // host is in every distinct fixture line (row 121 among them, which the CSV adapter
    // skips) and not in the first entry's line.
    let (set, logs, summary, mut budget) = mark_fixture(SQL_INJECTION);
    let file = propose_file(
        &set,
        &logs,
        &summary,
        &mut budget,
        &RedactionSettings::default(),
    );
    let host = file.get(HOST).unwrap();
    let distinct: std::collections::BTreeSet<&String> = lines.iter().collect();
    let archive_host = reference
        .unwrap()
        .into_iter()
        .find(|(fragment, _, _)| fragment == HOST)
        .unwrap();
    assert_eq!(archive_host.1, host.marked);
    assert_eq!(archive_host.1 + archive_host.2, distinct.len() as u64);
}
