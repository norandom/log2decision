//! Phrases (section Text search, whose banner is in `text`): a phrase is never read as
//! query syntax, the exact query matches the whole text only, and several phrases must
//! all hold.

use super::*;

/// The text of a phrase is searched for as it is: quotes, the operators of the text
/// index and the metacharacters of SQL and of LIKE mean nothing.
#[test]
fn a_phrase_is_never_read_as_query_syntax() {
    let scratch = Scratch::new("syntax");
    let stored = [
        r#"GET /a?q="quoted" value"#,
        r#"say ""twice"" here"#,
        "cats AND dogs",
        "cats and birds",
        "red OR blue",
        "NOT here",
        "NEAR(cats dogs, 5)",
        "wild* card",
        "wildcat card",
        "text : value",
        "text: other",
        "^GET at the start",
        "a ^GET in the middle",
        "o'brien'; DROP TABLE logs;--",
        "100% sure",
        "100 percent sure",
        "under_score",
        "underXscore",
        r"back\slash \n",
        "(paren) {brace} [bracket]",
        "col:text -minus +plus",
        "tab\there",
        "plain log line",
    ];
    let logs = plain(&stored);
    let store = store_of(&scratch, &logs, FILE);
    let path = scratch.paths().store_path("s");

    let phrases = [
        "\"",
        "\"\"",
        "\"quoted\"",
        "\"\"twice\"\"",
        "q=\"",
        "AND",
        "cats AND dogs",
        "cats AND birds",
        "\"cats\" AND \"dogs\"",
        "OR",
        "red OR blue",
        "red OR green",
        "NOT",
        "NOT here",
        "NEAR",
        "NEAR(cats dogs, 5)",
        "NEAR(",
        "*",
        "wild*",
        "wild* card",
        "wil*",
        ":",
        "text :",
        "text : value",
        "text:",
        "^",
        "^GET",
        "^GET at",
        "'",
        "';",
        "'; DROP TABLE logs;--",
        "' OR '1'='1",
        "%",
        "100%",
        "0% s",
        "_",
        "under_score",
        "r_s",
        "\\",
        "\\n",
        "back\\slash",
        "(",
        "(paren)",
        "{brace}",
        "[bracket]",
        "-minus",
        "+plus",
        "col:text",
        "\t",
        "tab\there",
        "?1",
        ":name",
        "logs_fts",
        "*:*",
        "text MATCH",
    ];
    for case_exact in [false, true] {
        for phrase in phrases {
            let expected = scan(&logs, |text| {
                if case_exact {
                    text.contains(phrase)
                } else {
                    text.to_lowercase().contains(&phrase.to_lowercase())
                }
            });
            let filter = Filter {
                case_exact,
                ..contains(&[phrase])
            };
            assert_eq!(
                found(&store, &filter),
                expected,
                "phrase {phrase:?}, case exact {case_exact}"
            );
        }
    }
    // The cases that would differ if a phrase were read as syntax.
    assert_eq!(
        found(&store, &contains(&["cats AND birds"])),
        ["cats and birds"]
    );
    assert_eq!(found(&store, &contains(&["red OR green"])), [] as [&str; 0]);
    assert_eq!(found(&store, &contains(&["wild*"])), ["wild* card"]);
    assert_eq!(
        found(&store, &contains(&["^GET"])),
        ["^GET at the start", "a ^GET in the middle"]
    );
    assert_eq!(found(&store, &contains(&["100%"])), ["100% sure"]);
    assert_eq!(found(&store, &contains(&["under_score"])), ["under_score"]);

    // The same holds for the exact text, the source and for several phrases at once.
    for text in stored {
        let filter = Filter {
            equals: Some(text.to_string()),
            ..Filter::default()
        };
        assert_eq!(found(&store, &filter), [text], "equals {text:?}");
        let filter = Filter {
            source: Some(text.to_string()),
            ..Filter::default()
        };
        assert_eq!(found(&store, &filter), [] as [&str; 0], "source {text:?}");
    }
    assert_eq!(
        found(&store, &contains(&["\"", "AND", "OR"])),
        [] as [&str; 0]
    );
    assert_eq!(
        found(&store, &contains(&["'; DROP", "logs;--"])),
        ["o'brien'; DROP TABLE logs;--"]
    );

    // Nothing was changed by any of it.
    assert_eq!(store.len().unwrap(), stored.len() as u64);
    drop(store);
    assert_fts_consistent(&path);
    let tables: i64 = read_only(&path)
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE name IN ('meta', 'logs', 'logs_fts')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(tables, 3);
}

/// The exact query: the whole text, byte for byte, whatever its length.
#[test]
fn the_exact_query_matches_the_whole_text_only() {
    let scratch = Scratch::new("equals");
    let long = format!("GET /long?{}", "abcdefghij".repeat(300));
    let logs = plain(&[
        "GET /a",
        "GET /a?x=1",
        "get /a",
        "ab",
        "abc",
        "",
        long.as_str(),
    ]);
    let store = store_of(&scratch, &logs, FILE);
    let equals = |text: &str| Filter {
        equals: Some(text.to_string()),
        ..Filter::default()
    };
    assert_eq!(found(&store, &equals("GET /a")), ["GET /a"]);
    assert_eq!(found(&store, &equals("get /a")), ["get /a"]);
    assert_eq!(found(&store, &equals("GET /A")), [] as [&str; 0]);
    assert_eq!(found(&store, &equals("ab")), ["ab"]);
    assert_eq!(found(&store, &equals("")), [""]);
    assert_eq!(found(&store, &equals(&long)), [long.as_str()]);
    assert_eq!(
        found(&store, &equals(&long[..long.len() - 1])),
        [] as [&str; 0]
    );
    // With a phrase as well: both must hold.
    let both = Filter {
        contains: vec!["x=".to_string()],
        ..equals("GET /a?x=1")
    };
    assert_eq!(found(&store, &both), ["GET /a?x=1"]);
    let both = Filter {
        contains: vec!["y=".to_string()],
        ..equals("GET /a?x=1")
    };
    assert_eq!(found(&store, &both), [] as [&str; 0]);

    assert!(store.explain(&equals("ab")).unwrap().scanned_phrases == ["ab"]);
    assert!(store.explain(&equals("GET /a")).unwrap().text_index);
}

/// Several phrases must all be contained; phrases that cannot be searched are named.
#[test]
fn several_phrases_must_all_hold_and_unusable_ones_are_refused() {
    let scratch = Scratch::new("phrases");
    let long = format!("GET /long?{}", "AbCdEfGhIj".repeat(300));
    let logs = plain(&["GET /a?x=1&y=2", "GET /a?x=1", "POST /a?y=2", long.as_str()]);
    let store = store_of(&scratch, &logs, FILE);

    assert_eq!(
        found(&store, &contains(&["x=1", "y=2"])),
        ["GET /a?x=1&y=2"]
    );
    assert_eq!(
        found(&store, &contains(&["x=1", "y=2", "POST"])),
        [] as [&str; 0]
    );

    let detail = invalid_query(store.text_search(&contains(&["x=1", ""]), 10).unwrap_err());
    assert!(detail.contains("empty"), "{detail}");

    // No stored text holds a NUL character, so nothing matches; the phrase is not cut
    // at the NUL.
    assert_eq!(found(&store, &contains(&["GET\0 /a"])), [] as [&str; 0]);
    assert_eq!(found(&store, &contains(&["\0"])), [] as [&str; 0]);

    // A long phrase is searched whatever its length, in both case modes: the text
    // index is given short pieces of it and the comparison decides.
    let phrase = &long[4..2_500];
    let exact = Filter {
        case_exact: true,
        ..contains(&[phrase])
    };
    assert_eq!(found(&store, &exact), [long.as_str()]);
    let other_case = phrase.to_lowercase();
    assert_eq!(
        found(
            &store,
            &Filter {
                case_exact: true,
                ..contains(&[&other_case])
            }
        ),
        [] as [&str; 0]
    );
    assert_eq!(found(&store, &contains(&[phrase])), [long.as_str()]);
    assert_eq!(found(&store, &contains(&[&other_case])), [long.as_str()]);
    // One character off anywhere, and nothing is found, although every piece given to
    // the index is still in the text.
    let mut off = phrase.to_string();
    off.replace_range(1_000..1_001, "#");
    assert_eq!(found(&store, &contains(&[&off])), [] as [&str; 0]);
    assert!(store.explain(&contains(&[&off])).unwrap().text_index);
}
