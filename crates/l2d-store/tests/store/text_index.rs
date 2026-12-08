//! The text index: the bundled SQLite has FTS5 with the trigram tokenizer (section The
//! dependency), and FTS5 queries match the stored text, also after a restart, and
//! follow every add (section Text index).

use super::*;

// ---------------------------------------------------------------------------------------
// The dependency
// ---------------------------------------------------------------------------------------

/// The design asks for bundled SQLite with FTS5. Release 0.32 of the binding has no
/// feature of that name; the bundled source is compiled with the extension. This fails
/// if a change of the dependency loses it or the `trigram` tokenizer (SQLite 3.34).
#[test]
fn the_bundled_sqlite_has_fts5_with_the_trigram_tokenizer() {
    let connection = Connection::open_in_memory().unwrap();
    let fts5: bool = connection
        .query_row(
            "SELECT sqlite_compileoption_used('ENABLE_FTS5')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(fts5, "the linked SQLite was built without FTS5");
    let version: String = connection
        .query_row("SELECT sqlite_version()", [], |row| row.get(0))
        .unwrap();
    let parts: Vec<u32> = version
        .split('.')
        .map(|part| part.parse().unwrap())
        .collect();
    assert!(
        (parts[0], parts[1]) >= (3, 34),
        "SQLite {version} has no trigram tokenizer"
    );
    connection
        .execute_batch("CREATE VIRTUAL TABLE probe USING fts5(text, tokenize = 'trigram')")
        .expect("the trigram tokenizer is available");
    // The SQLite that is linked is the one whose source ships with the binding, not a
    // system library that an environment variable of the build put in its place: the
    // version the linked library reports is the version of the bundled header.
    let bundled = std::ffi::CStr::from_bytes_with_nul(rusqlite::ffi::SQLITE_VERSION)
        .expect("the header's version is a C string")
        .to_str()
        .unwrap();
    assert_eq!(version, bundled);
    assert_eq!(
        bundled, "3.46.0",
        "the bundled SQLite changed: re-check the workspace manifest"
    );
}

// ---------------------------------------------------------------------------------------
// Text index
// ---------------------------------------------------------------------------------------

#[test]
fn fts5_queries_match_the_stored_text_also_after_a_restart() {
    let scratch = Scratch::new("fts");
    let paths = scratch.paths();
    let logs = fixture_logs();
    let mut store = Store::create(
        &paths,
        "fixture",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    store
        .add_with(
            &rows(&logs, SOURCE, 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    drop(store);
    // A restart in between.
    drop(Store::open(&paths, "fixture").unwrap());
    let path = paths.store_path("fixture");

    let phrases = [
        "/tienda1/publico/buscar.jsp",
        "UNION SELECT",
        "<script>alert(\"xss\")</script>",
        "' OR '1'='1",
        "%27%3B+DROP+TABLE",
        "../../../../etc/passwd",
        "'; DROP TABLE usuarios; --",
        "login=javier&direccion=Calle+Mayor",
        "pwd",
        // The index ignores ASCII case.
        "union select",
    ];
    for phrase in phrases {
        let found = fts_ids(&path, phrase);
        assert!(!found.is_empty(), "'{phrase}' matches nothing");
        assert!(found.len() < 169, "'{phrase}' matches everything");
        assert_eq!(
            found,
            scan_ids(&logs, SOURCE, phrase),
            "'{phrase}': the index and a scan of the texts disagree"
        );
    }
    // A whole text is found exactly.
    let whole = logs.records().nth(100).unwrap().text;
    assert_eq!(fts_ids(&path, &whole), [log_id(SOURCE, &whole)]);
    // What is in no text matches nothing.
    assert!(fts_ids(&path, "no such text anywhere").is_empty());
    assert_fts_consistent(&path);
}

#[test]
fn the_text_index_follows_every_add() {
    let scratch = Scratch::new("fts-adds");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let first = logs_of(&[
        record("GET /a?name=señor+núñez", Label::Good, None, 1),
        record("line one\nline two with a\ttab", Label::Unknown, None, 1),
    ]);
    store
        .add_with(
            &rows(&first, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let second = logs_of(&[record("GET /b?name=núñez", Label::Bad, None, 1)]);
    store
        .add_with(
            &rows(&second, "b.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    drop(store);
    let path = paths.store_path("s");

    assert_eq!(
        fts_ids(&path, "núñez"),
        [
            log_id("a.log", "GET /a?name=señor+núñez"),
            log_id("b.log", "GET /b?name=núñez")
        ]
    );
    assert_eq!(
        fts_ids(&path, "one\nline"),
        [log_id("a.log", "line one\nline two with a\ttab")]
    );
    assert_fts_consistent(&path);
}
