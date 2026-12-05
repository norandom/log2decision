//! A store scope resolves native store IDs within its pinned snapshot.

use super::*;

#[test]
fn a_store_scope_resolves_native_store_ids_within_its_pinned_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let rows = [("login failed", 3), ("login ok", 1), ("ping", 7)];
    let first = store(dir.path(), "first", &rows);
    let mut budget = budget();
    let scope = Scope::open_store(&first, &settings(dir.path(), "work"), &mut budget).unwrap();
    assert_eq!(budget.held_bytes(), 0);
    assert_eq!((scope.originals(), scope.occurrences()), (3, 11));
    assert!(matches!(scope.source(), MarkedSource::Store(_)));

    let selection = SelectionSet::search_store(
        "login",
        SearchQuery::literal("login"),
        SearchSettings::default(),
        &first,
        &mut budget,
    )
    .unwrap();
    let mut found = Vec::new();
    scope
        .join_selection(&selection, &mut budget, |member, original| {
            assert_eq!(*member, Member::StoreId(original.native_id.to_hex()));
            found.push(original.clone());
            Ok(())
        })
        .unwrap();
    found.sort_by_key(|original| original.id);
    assert_eq!(found.len(), 2);
    assert_eq!(
        found[0].native_id.to_hex(),
        log_id("synthetic", "login failed")
    );
    assert_eq!(found[0].occurrences, 3);
    assert!(matches!(found[0].first, Locator::StoreRow { .. }));
    assert_eq!(found[1].occurrences, 1);

    // A position names a record of an input, never a stored log.
    let error = scope
        .join_keys(
            scope.source(),
            [NativeKey::Position(1)],
            &mut budget,
            |_, _| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(error, JoinError::KeyKind { .. }), "{error}");
    // The existing policy accepts file and archive queries only.
    let report = policy_report(None, &[(log_id("synthetic", "ping"), "ping")]);
    let error = joined_policy(&scope, &report).unwrap_err();
    assert!(
        matches!(error, JoinError::UnsupportedProducer { .. }),
        "{error}"
    );

    // Another snapshot of the same logs plus one: the old selection is refused.
    let mut more = rows.to_vec();
    more.push(("login denied", 1));
    let second = store(dir.path(), "second", &more);
    let wider = Scope::open_store(&second, &settings(dir.path(), "wider"), &mut budget).unwrap();
    assert_ne!(scope.handle(), wider.handle());
    let error = joined_selection(&wider, &selection).unwrap_err();
    assert!(matches!(error, JoinError::SourceChanged { .. }), "{error}");
    // A store key against a file scope is another kind of source.
    let path = file(dir.path(), "auth.log", "login failed\n");
    let lines = Scope::open_file(
        &path,
        &LinesAdapter,
        &settings(dir.path(), "lines"),
        &mut budget,
    )
    .unwrap()
    .0;
    let error = joined_selection(&lines, &selection).unwrap_err();
    assert!(matches!(error, JoinError::SourceKind { .. }), "{error}");
}
