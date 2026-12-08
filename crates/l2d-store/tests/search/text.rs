//! Text search (5.2): a containment query returns the stored rows that contain the
//! phrase, the stored and hits frames have their schemas, case is ignored unless the
//! search is case-exact, and short phrases are answered by a scan.

use super::*;

// ---------------------------------------------------------------------------------------
// Text search (5.2)
// ---------------------------------------------------------------------------------------

/// A containment query returns the stored rows whose text contains the phrase, in the
/// order they were stored, with every column of the stored row.
#[test]
fn text_search_returns_the_stored_rows_that_contain_the_phrase() {
    let scratch = Scratch::new("contain");
    let logs = fixture_logs();
    let source = "tests/fixtures/mini-labelled.csv";
    let store = store_of(&scratch, &logs, source);

    for phrase in ["login", "select", "/shop", "id=", "../"] {
        let lower = phrase.to_ascii_lowercase();
        let expected = scan(&logs, |text| text.to_ascii_lowercase().contains(&lower));
        assert_eq!(found(&store, &contains(&[phrase])), expected, "{phrase}");
    }
    assert!(
        !found(&store, &contains(&["id="])).is_empty(),
        "the fixture has logs with a parameter"
    );

    // Every column, for all rows: an empty filter matches every log.
    let all = store.text_search(&Filter::default(), usize::MAX).unwrap();
    assert_eq!(**all.schema(), stored_schema());
    assert_eq!(all.height(), 169);
    let expected = rows(&logs, source);
    assert_eq!(
        ids(&all),
        scan(&logs, |_| true)
            .iter()
            .map(|text| log_id(source, text))
            .collect::<Vec<_>>()
    );
    for column in [TEXT, SOURCE, OCCURRENCES, LABEL, GROUP, TRUNCATED] {
        assert!(
            all.column(column)
                .unwrap()
                .equals_missing(expected.column(column).unwrap()),
            "column {column} came back changed"
        );
    }
    assert_eq!(vectors(&all), vectors(&expected));

    // The limit keeps the first rows in insertion order.
    let first = store.text_search(&Filter::default(), 5).unwrap();
    assert_eq!(texts(&first), texts(&all)[..5]);
    assert_eq!(
        store.text_search(&Filter::default(), 0).unwrap().height(),
        0
    );
    assert_eq!(
        **store
            .text_search(&contains(&["no log holds this"]), 10)
            .unwrap()
            .schema(),
        stored_schema()
    );
}

/// The stored schema is the rows frame with the id in front.
#[test]
fn the_stored_and_hits_frames_have_the_documented_schemas() {
    let list = |schema: &l2d_core::polars::prelude::Schema| -> Vec<String> {
        schema
            .iter()
            .map(|(name, dtype)| format!("{name} {dtype}"))
            .collect()
    };
    let mut expected = vec!["id str".to_string()];
    expected.extend(list(&rows_schema()));
    assert_eq!(list(&stored_schema()), expected);
    assert_eq!(
        list(&hits_schema()),
        [
            "query u32",
            "distance f32",
            "id str",
            "text str",
            "source str",
            "occurrences u32",
            "label str",
            "group str",
            "truncated bool",
            "text_longer_than_input bool",
            "empty bool"
        ]
    );
}

/// The index ignores case; a case-exact search is answered correctly all the same.
#[test]
fn text_search_ignores_case_unless_the_search_is_case_exact() {
    let scratch = Scratch::new("case");
    let logs = plain(&[
        "GET /Login?user=Admin",
        "get /login?user=admin",
        "GET /LOGIN?USER=ADMIN",
        "POST /logout",
        "ÄÖÜ im Pfad /straße",
        "äöü im pfad /STRASSE",
    ]);
    let store = store_of(&scratch, &logs, FILE);

    assert_eq!(
        found(&store, &contains(&["/LOGIN"])),
        [
            "GET /Login?user=Admin",
            "get /login?user=admin",
            "GET /LOGIN?USER=ADMIN"
        ]
    );
    let exact = |phrases: &[&str]| Filter {
        case_exact: true,
        ..contains(phrases)
    };
    assert_eq!(
        found(&store, &exact(&["/LOGIN"])),
        ["GET /LOGIN?USER=ADMIN"]
    );
    assert_eq!(
        found(&store, &exact(&["/Login"])),
        ["GET /Login?user=Admin"]
    );
    assert_eq!(found(&store, &exact(&["/lOGIN"])), [] as [&str; 0]);

    // Beyond ASCII the index folds case as well; it does not expand characters.
    assert_eq!(
        found(&store, &contains(&["äöü"])),
        ["ÄÖÜ im Pfad /straße", "äöü im pfad /STRASSE"]
    );
    assert_eq!(found(&store, &exact(&["äöü"])), ["äöü im pfad /STRASSE"]);
    assert_eq!(
        found(&store, &contains(&["straße"])),
        ["ÄÖÜ im Pfad /straße"]
    );
}

/// The trigram index cannot answer a phrase of one or two characters; a scan does, with
/// the same meaning, and the store says so.
#[test]
fn phrases_shorter_than_three_characters_are_answered_by_a_scan() {
    let scratch = Scratch::new("short");
    let logs = plain(&[
        "GET /a?x=1",
        "GET /b?X=2",
        "POST /c",
        "Ä",
        "ä und ö",
        "no question mark here",
    ]);
    let store = store_of(&scratch, &logs, FILE);

    assert_eq!(
        found(&store, &contains(&["?"])),
        ["GET /a?x=1", "GET /b?X=2"]
    );
    assert_eq!(
        found(&store, &contains(&["x="])),
        ["GET /a?x=1", "GET /b?X=2"]
    );
    assert_eq!(found(&store, &contains(&["ä"])), ["Ä", "ä und ö"]);
    let exact = |phrases: &[&str]| Filter {
        case_exact: true,
        ..contains(phrases)
    };
    assert_eq!(found(&store, &exact(&["x="])), ["GET /a?x=1"]);
    assert_eq!(found(&store, &exact(&["X="])), ["GET /b?X=2"]);
    assert_eq!(found(&store, &exact(&["Ä"])), ["Ä"]);
    // A short phrase beside a long one: the index narrows, the scan decides.
    assert_eq!(found(&store, &contains(&["GET", "=2"])), ["GET /b?X=2"]);

    let explained = store.explain(&contains(&["x="])).unwrap();
    assert!(!explained.text_index);
    assert_eq!(explained.scanned_phrases, ["x="]);
    let explained = store.explain(&contains(&["GET", "=2"])).unwrap();
    assert!(explained.text_index);
    assert_eq!(explained.scanned_phrases, ["=2"]);
    let explained = store.explain(&contains(&["GET /"])).unwrap();
    assert!(explained.text_index);
    assert!(explained.scanned_phrases.is_empty());
    assert!(
        explained.steps.iter().any(|step| step.contains("logs_fts")),
        "{:?}",
        explained.steps
    );
}
