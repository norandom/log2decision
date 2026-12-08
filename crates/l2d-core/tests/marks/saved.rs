//! Mark sets saved and loaded: a mark set survives save and load, a name in use is
//! refused, de-selections are kept, a file that is not a mark set is not loaded, and an
//! input whose content hash differs, or a store whose content changes while it is
//! marked, is refused.

use super::*;

#[test]
fn a_mark_set_survives_save_and_load() {
    let scratch = Scratch::new("save-load");
    let paths = scratch.project();
    let set = mark(MarkQuery::Regex {
        pattern: DROP_TABLE_PATTERN.into(),
    });

    let saved = set.save(&paths, &budget()).unwrap();
    assert_eq!(saved, paths.root.join("marks").join("attacks.json"));
    assert_eq!(saved, paths.mark_set_path("attacks"));

    let loaded = MarkSet::load(&paths, "attacks", &budget()).unwrap();
    assert!(loaded.try_eq(&set).unwrap());
    assert_eq!(loaded.positions(), DROP_TABLE);
    assert_eq!(loaded.count(), 8);

    // The file names what the requirement asks for, readable as JSON.
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&saved).unwrap()).unwrap();
    assert_eq!(json["name"], "attacks");
    assert_eq!(json["label"], "bad");
    assert_eq!(json["query"]["kind"], "regex");
    assert_eq!(json["query"]["pattern"], DROP_TABLE_PATTERN);
    assert_eq!(json["source"]["kind"], "input");
    assert_eq!(
        json["source"]["content_sha256"],
        set.input().unwrap().content_sha256.as_str()
    );
    assert_eq!(json["count"], 8);
    assert_eq!(json["ids"].as_array().unwrap().len(), 0);
    assert_eq!(json["positions"].as_array().unwrap().len(), 8);
    assert_eq!(json["deselected"].as_array().unwrap().len(), 0);

    // Saving the same mark set again changes nothing; nothing else is left behind.
    assert_eq!(set.save(&paths, &budget()).unwrap(), saved);
    let (logs, summary, budget) = read(&fixture_path());
    let other = MarkSet::mark(
        "union",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    other.save(&paths, &budget).unwrap();
    assert_eq!(MarkSet::list(&paths).unwrap(), ["attacks", "union"]);
    let files: Vec<String> = std::fs::read_dir(paths.marks_dir())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(files.len(), 2, "{files:?}");
}

#[test]
fn a_name_in_use_by_another_mark_set_is_refused() {
    let scratch = Scratch::new("name-in-use");
    let paths = scratch.project();
    mark(MarkQuery::Regex {
        pattern: DROP_TABLE_PATTERN.into(),
    })
    .save(&paths, &budget())
    .unwrap();
    let error = mark(MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    })
    .save(&paths, &budget())
    .unwrap_err();
    assert!(
        matches!(&error, L2dError::Refused { reason } if reason.contains("attacks")),
        "{error:?}"
    );
    // The first one is still there as it was.
    let loaded = MarkSet::load(&paths, "attacks", &budget()).unwrap();
    assert_eq!(loaded.positions(), DROP_TABLE);
}

#[test]
fn deselection_of_single_logs_is_recorded_and_kept() {
    let scratch = Scratch::new("deselect");
    let paths = scratch.project();
    let (logs, _, _) = read(&fixture_path());
    let mut set = mark(MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    });
    set.save(&paths, &budget()).unwrap();

    set.deselect(&[57, 188]).unwrap();
    set.deselect(&[57]).unwrap();
    assert_eq!(set.deselected(), [57, 188]);
    assert_eq!(set.count(), 4, "the count is of the logs marked");
    assert_eq!(set.selected().collect::<Vec<_>>(), [7, 83]);
    assert_eq!(set.selected_count(), 2);
    let marked: Vec<u64> = set
        .marked_in(&logs)
        .unwrap()
        .records()
        .map(|record| record.first_position)
        .collect();
    assert_eq!(marked, [7, 83], "de-selected logs are left out");

    // A position that is not marked cannot be de-selected; nothing changes.
    let error = set.deselect(&[1, 7]).unwrap_err();
    assert!(
        matches!(&error, L2dError::InvalidInput { detail } if detail.contains('1')),
        "{error:?}"
    );
    assert_eq!(set.deselected(), [57, 188]);

    // The de-selection is saved over the same mark set, and loaded back.
    set.save(&paths, &budget()).unwrap();
    let loaded = MarkSet::load(&paths, "attacks", &budget()).unwrap();
    assert_eq!(loaded.deselected(), [57, 188]);
    assert!(loaded.try_eq(&set).unwrap());
}

#[test]
fn an_input_whose_hash_differs_is_refused() {
    let scratch = Scratch::new("changed-input");
    let set = mark(MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    });
    let (_, same, _) = read(&fixture_path());
    set.require_input(&same, None).unwrap();

    // The fixture with one row changed: same rows, other content.
    let original = std::fs::read_to_string(fixture_path()).unwrap();
    let changed = original.replacen("pagina=12,good", "pagina=13,good", 1);
    assert_ne!(changed, original);
    let path = scratch.dir.join("changed.csv");
    std::fs::write(&path, changed).unwrap();
    let (_, other, _) = read(&path);

    let error = set.require_input(&other, None).unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains(&same.content_sha256), "{reason}");
    assert!(reason.contains(&other.content_sha256), "{reason}");
    assert!(reason.contains("attacks"), "{reason}");
}

#[test]
fn loading_what_is_not_a_mark_set_is_refused() {
    let scratch = Scratch::new("not-a-mark-set");
    let paths = scratch.project();
    let missing = MarkSet::load(&paths, "nothing", &budget()).unwrap_err();
    assert!(matches!(missing, L2dError::Missing { .. }), "{missing:?}");
    assert_eq!(MarkSet::list(&paths).unwrap(), Vec::<String>::new());

    std::fs::create_dir_all(paths.marks_dir()).unwrap();
    std::fs::write(paths.mark_set_path("junk"), b"{ not json").unwrap();
    let junk = MarkSet::load(&paths, "junk", &budget()).unwrap_err();
    assert!(matches!(junk, L2dError::Refused { .. }), "{junk:?}");

    // A file whose count does not match its positions is not taken either.
    let set = mark(MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    });
    set.save(&paths, &budget()).unwrap();
    let path = paths.mark_set_path("attacks");
    let edited = std::fs::read_to_string(&path)
        .unwrap()
        .replace("\"count\": 4", "\"count\": 5");
    std::fs::write(&path, edited).unwrap();
    let wrong = MarkSet::load(&paths, "attacks", &budget()).unwrap_err();
    assert!(
        matches!(&wrong, L2dError::Refused { reason } if reason.contains("count")),
        "{wrong:?}"
    );
}

/// A store whose logs change after its content hash is first taken: every call of
/// `content_sha256` gives the next hash. Its one log contains the phrase.
struct ChangingStore {
    hashes_taken: Cell<u32>,
}

impl MarkStore for ChangingStore {
    fn store_name(&self) -> &str {
        "changing"
    }

    fn content_sha256(&self, _: &mut MemoryBudget) -> Result<String, L2dError> {
        let taken = self.hashes_taken.get();
        self.hashes_taken.set(taken + 1);
        Ok(format!("{taken:064x}"))
    }

    fn phrase_ids(
        &self,
        _: &str,
        _: u64,
        _: &mut MemoryBudget,
        each: &mut dyn FnMut(&str),
    ) -> Result<(), L2dError> {
        each(&"a".repeat(64));
        Ok(())
    }

    fn text_batches(
        &self,
        _: u64,
        _: u64,
        _: &mut MemoryBudget,
        _: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError> {
        Ok(())
    }
}

#[test]
fn a_store_that_changes_while_it_is_marked_is_refused() {
    let store = ChangingStore {
        hashes_taken: Cell::new(0),
    };
    let error = MarkSet::mark_store(
        "changing",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION".into(),
        },
        &store,
        &mut budget(),
    )
    .unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains(&format!("{:064x}", 0)), "{reason}");
    assert!(reason.contains(&format!("{:064x}", 1)), "{reason}");
    assert!(reason.contains("changed while"), "{reason}");
}
