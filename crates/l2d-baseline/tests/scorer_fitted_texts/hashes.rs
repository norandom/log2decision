//! The hashes of the fitted texts in a scorer of the present form: the fit knows every
//! labelled text it was fitted on and no other, the hash is the documented one, the
//! hashes are saved sorted in their own file, a file that does not verify is refused,
//! and the fit counts them in its memory estimate; the earlier form: `earlier_form.rs`.

use super::*;

#[test]
fn a_fit_knows_every_labelled_text_it_was_fitted_on_and_no_other() {
    let (logs, _) = fixture();
    let scorer = fitted();
    assert!(scorer.has_fitted_text_hashes());
    assert_eq!(scorer.fitted_text_hashes(), Some(168));
    for record in logs.records() {
        let expected = record.label != Label::Unknown;
        assert_eq!(
            scorer.was_fitted_on_text(&record.text),
            Some(expected),
            "{} ({:?})",
            record.text,
            record.label
        );
    }
    assert_eq!(scorer.was_fitted_on_text(""), Some(false));
    assert_eq!(scorer.was_fitted_on_text("never seen"), Some(false));
    // A text is compared as its bytes: nothing is trimmed or folded.
    let first = logs.records().next().unwrap().text;
    assert_eq!(scorer.was_fitted_on_text(&format!("{first} ")), Some(false));
    assert_eq!(
        scorer.was_fitted_on_text(&first.to_uppercase()),
        Some(false)
    );
}

#[test]
fn the_text_hash_is_the_documented_one() {
    assert_eq!((TEXT_HASH_BYTES, TEXT_HASH_NAME), (16, "sha256-128"));
    for text in ["", "a", "GET /index.jsp?id=1", "\u{e9}t\u{e9}\n"] {
        assert_eq!(text_hash(text), documented_hash(text), "{text:?}");
    }
}

#[test]
fn the_hashes_are_saved_sorted_in_their_own_file_and_described_in_the_manifest() {
    let (logs, _) = fixture();
    let scorer = fitted();
    let scratch = Scratch::new("layout");
    let dir = scorer.save(&scratch.paths(), "texts").unwrap();
    assert_eq!(
        files_of(&dir),
        [MANIFEST_FILE, FITTED_TEXTS_FILE, WEIGHTS_FILE]
    );
    assert_eq!(FITTED_TEXTS_FILE, "fitted-texts.bin");

    let bytes = std::fs::read(dir.join(FITTED_TEXTS_FILE)).unwrap();
    assert_eq!(bytes.len(), 168 * 16);
    let stored: Vec<[u8; 16]> = bytes.as_chunks::<16>().0.to_vec();
    assert!(stored.windows(2).all(|pair| pair[0] < pair[1]), "sorted");
    let mut expected: Vec<[u8; 16]> = logs
        .records()
        .filter(|record| record.label != Label::Unknown)
        .map(|record| documented_hash(&record.text))
        .collect();
    expected.sort_unstable();
    assert_eq!(stored, expected);

    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["format"], 2);
    assert_eq!(manifest["fitted_texts"]["file"], "fitted-texts.bin");
    assert_eq!(manifest["fitted_texts"]["hash"], "sha256-128");
    assert_eq!(manifest["fitted_texts"]["count"], 168);
    assert_eq!(manifest["fitted_texts"]["sha256"], content_sha256(&bytes));

    let loaded = BaselineScorer::load(&dir).unwrap();
    assert_eq!(&loaded, scorer);
    assert_eq!(loaded.fitted_text_hashes(), Some(168));
}

#[test]
fn a_hash_file_that_does_not_verify_is_refused() {
    let scorer = fitted();
    let scratch = Scratch::new("corrupt");
    let dir = scorer.save(&scratch.paths(), "texts").unwrap();
    let path = dir.join(FITTED_TEXTS_FILE);
    let good = std::fs::read(&path).unwrap();
    let manifest_path = dir.join(MANIFEST_FILE);
    let manifest = std::fs::read_to_string(&manifest_path).unwrap();

    // One bit changed.
    let mut changed = good.clone();
    changed[5] ^= 1;
    std::fs::write(&path, &changed).unwrap();
    let reason = refusal(BaselineScorer::load(&dir).unwrap_err());
    assert!(reason.contains(FITTED_TEXTS_FILE), "{reason}");

    // An entry removed.
    std::fs::write(&path, &good[16..]).unwrap();
    let reason = refusal(BaselineScorer::load(&dir).unwrap_err());
    assert!(reason.contains(FITTED_TEXTS_FILE), "{reason}");

    // The file gone: a missing item with its place.
    std::fs::remove_file(&path).unwrap();
    match BaselineScorer::load(&dir).unwrap_err() {
        L2dError::Missing { item, expected_at } => {
            assert!(item.contains(FITTED_TEXTS_FILE), "{item}");
            assert_eq!(expected_at, path);
        }
        other => panic!("{other:?}"),
    }
    std::fs::write(&path, &good).unwrap();
    assert_eq!(&BaselineScorer::load(&dir).unwrap(), scorer);

    // The manifest names another file: never opened.
    let outside = scratch.root.join("outside.bin");
    std::fs::write(&outside, &good).unwrap();
    for name in ["../../../outside.bin", "weights.bin", ""] {
        let edited = manifest.replacen(
            "\"file\": \"fitted-texts.bin\"",
            &format!("\"file\": \"{name}\""),
            1,
        );
        assert_ne!(edited, manifest);
        std::fs::write(&manifest_path, edited).unwrap();
        let reason = refusal(BaselineScorer::load(&dir).unwrap_err());
        assert!(reason.contains("fitted_texts"), "{name}: {reason}");
    }
    // Another hash rule, or a count that the file does not have.
    for (from, to) in [
        ("\"hash\": \"sha256-128\"", "\"hash\": \"md5\""),
        ("\"count\": 168", "\"count\": 167"),
    ] {
        let edited = manifest.replacen(from, to, 1);
        assert_ne!(edited, manifest);
        std::fs::write(&manifest_path, edited).unwrap();
        let reason = refusal(BaselineScorer::load(&dir).unwrap_err());
        assert!(reason.contains("fitted"), "{from}: {reason}");
    }
    // Format 1 never had the entry.
    let edited = manifest.replacen("\"format\": 2", "\"format\": 1", 1);
    std::fs::write(&manifest_path, edited).unwrap();
    assert!(matches!(
        BaselineScorer::load(&dir).unwrap_err(),
        L2dError::Refused { .. }
    ));
    // A format of the future is not guessed at.
    let edited = manifest.replacen("\"format\": 2", "\"format\": 3", 1);
    std::fs::write(&manifest_path, edited).unwrap();
    let reason = refusal(BaselineScorer::load(&dir).unwrap_err());
    assert!(reason.contains("format 3"), "{reason}");
}

#[test]
fn the_fit_counts_the_hashes_in_its_memory_estimate_and_the_scorer_says_what_it_keeps() {
    // 2,000 labelled rows of one short text each: the hashes are 32,000 bytes.
    let records: Vec<LogRecord> = (0..2_000)
        .map(|index| LogRecord {
            text: format!(
                "row {index:04} {}",
                if index % 2 == 0 { "ok" } else { "' OR 1=1" }
            ),
            label: if index % 2 == 0 {
                Label::Good
            } else {
                Label::Bad
            },
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    let logs = LogsFrame::from_records(&records).unwrap();
    let settings = BaselineSettings {
        buckets: 256,
        max_iter: 5,
        ..BaselineSettings::default()
    };
    let scorer = BaselineScorer::fit_with(&logs, &[], &settings, &budget()).unwrap();
    let report = scorer.fit_report();
    let longest = records.iter().map(|r| r.text.len() as u64).max().unwrap();
    // Above the sample size the entries are an estimate; everything else is exact.
    let without_entries = (report.rows + 1) * 8
        + report.rows
        + 48 * 257 * 8
        + 6 * report.rows * 8
        + longest * 3 * 40
        + report.rows * 16;
    assert!(report.estimated_bytes >= without_entries + report.stored_entries * 12);
    assert!(
        report.estimated_bytes < without_entries + report.stored_entries * 12 * 2,
        "{report:?}"
    );

    assert_eq!(scorer.fitted_text_hashes(), Some(2_000));
    let kept = scorer.held_bytes();
    assert!(kept >= 256 * 8 + 2_000 * 16, "{kept}");
    assert!(kept < 256 * 8 + 2_000 * 16 + 4_096, "{kept}");

    // What a load needs is stated from the files, before anything is read.
    let scratch = Scratch::new("load-bytes");
    let dir = scorer.save(&scratch.paths(), "big").unwrap();
    let needed = BaselineScorer::load_bytes(&dir);
    assert!(needed >= 2 * 256 * 8 + 2_000 * 16, "{needed}");
    assert!(needed < 256 * 1024, "{needed}");
    assert_eq!(BaselineScorer::load_bytes(&scratch.root.join("absent")), 0);
}
