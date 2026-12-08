//! What create and open refuse (section Create and open, whose banner is in `create`):
//! a name that exists, a missing store, names that are not plain file names, an
//! identity that cannot be one, a file that is not a store.

use super::*;

#[test]
fn create_refuses_a_name_that_exists_and_leaves_the_store_as_it_was() {
    let scratch = Scratch::new("exists");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store =
        Store::create(&paths, "kept", VectorOrigin::without_release(&identity())).unwrap();
    store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    drop(store);
    let before = dump(&paths.store_path("kept"));

    let other = EncoderIdentity {
        name: "other".to_string(),
        ..identity()
    };
    let error = Store::create(&paths, "kept", VectorOrigin::without_release(&other))
        .expect_err("the name is taken");
    match &error {
        StoreError::Exists { name, at } => {
            assert_eq!(name, "kept");
            assert_eq!(at, &paths.store_path("kept"));
        }
        other => panic!("expected Exists, got {other:?}"),
    }
    assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));
    assert_eq!(dump(&paths.store_path("kept")), before);
    let store = Store::open(&paths, "kept").unwrap();
    assert_eq!(store.identity(), &identity());
}

#[test]
fn open_names_a_missing_store_and_where_it_was_expected() {
    let scratch = Scratch::new("missing");
    let paths = scratch.paths();
    let error = Store::open(&paths, "absent").expect_err("there is no such store");
    assert_eq!(
        error,
        StoreError::Missing {
            name: "absent".to_string(),
            expected_at: paths.store_path("absent"),
        }
    );
    let message = error.to_string();
    assert!(message.contains("absent"), "{message}");
    assert!(
        message.contains(&paths.store_path("absent").display().to_string()),
        "{message}"
    );
    // Requirement 10.5, exit code 3.
    assert_eq!(
        L2dError::from(error),
        L2dError::Missing {
            item: "store absent".to_string(),
            expected_at: paths.store_path("absent"),
        }
    );
    // Looking for a store does not create anything.
    assert!(!paths.stores_dir().exists());
}

#[test]
fn names_that_are_not_plain_file_names_are_rejected() {
    let scratch = Scratch::new("names");
    let paths = scratch.paths();
    let too_long = "n".repeat(MAX_NAME_BYTES + 1);
    for name in [
        "", ".hidden", "a/b", "a\\b", "..", "a b", "a:b", "größe", &too_long,
    ] {
        for error in [
            Store::create(&paths, name, VectorOrigin::without_release(&identity()))
                .expect_err("create refuses the name"),
            Store::open(&paths, name).expect_err("open refuses the name"),
        ] {
            assert!(
                matches!(error, StoreError::InvalidName { .. }),
                "name {name:?}: {error:?}"
            );
            assert!(matches!(
                L2dError::from(error),
                L2dError::InvalidInput { .. }
            ));
        }
    }
    assert!(!paths.stores_dir().exists(), "nothing was created");
    let longest = "n".repeat(MAX_NAME_BYTES);
    Store::create(&paths, &longest, VectorOrigin::without_release(&identity()))
        .expect("a name of the longest length is fine");
    Store::create(
        &paths,
        "csic-2010_v1.a",
        VectorOrigin::without_release(&identity()),
    )
    .expect("the allowed characters");
}

#[test]
fn create_refuses_an_identity_that_cannot_be_one() {
    let scratch = Scratch::new("identity");
    let paths = scratch.paths();
    let unusable = [
        EncoderIdentity {
            name: String::new(),
            ..identity()
        },
        EncoderIdentity {
            revision: String::new(),
            ..identity()
        },
        EncoderIdentity {
            dimension: 0,
            ..identity()
        },
    ];
    for given in unusable {
        let error = Store::create(&paths, "s", VectorOrigin::without_release(&given))
            .expect_err("the identity is unusable");
        assert!(
            matches!(error, StoreError::InvalidIdentity { .. }),
            "{given:?}: {error:?}"
        );
        assert!(matches!(
            L2dError::from(error),
            L2dError::InvalidInput { .. }
        ));
    }
    assert!(scratch.store_files().is_empty(), "nothing was created");
}

#[test]
fn open_refuses_a_file_that_is_not_a_store() {
    let scratch = Scratch::new("not-a-store");
    let paths = scratch.paths();
    std::fs::create_dir_all(paths.stores_dir()).unwrap();

    // Not a database at all.
    std::fs::write(paths.store_path("garbage"), [b'x'; 4096]).unwrap();
    // An empty file: what an interrupted creation leaves behind.
    std::fs::write(paths.store_path("empty"), b"").unwrap();
    // A database of some other program.
    let foreign = Connection::open(paths.store_path("foreign")).unwrap();
    foreign
        .execute_batch("CREATE TABLE logs (id TEXT); CREATE TABLE meta (x);")
        .unwrap();
    drop(foreign);
    // A store written by a later version of the tool.
    drop(Store::create(&paths, "newer", VectorOrigin::without_release(&identity())).unwrap());
    let newer = Connection::open(paths.store_path("newer")).unwrap();
    newer
        .pragma_update(None, "user_version", SCHEMA_VERSION + 1)
        .unwrap();
    drop(newer);

    for name in ["garbage", "empty", "foreign", "newer"] {
        let before = std::fs::read(paths.store_path(name)).unwrap();
        let error = Store::open(&paths, name).expect_err("the file is not a usable store");
        let StoreError::Failed { detail } = &error else {
            panic!("{name}: expected Failed, got {error:?}");
        };
        assert!(
            detail.contains(&paths.store_path(name).display().to_string()),
            "{name}: {detail}"
        );
        if name == "newer" {
            assert!(
                detail.contains(&(SCHEMA_VERSION + 1).to_string()),
                "{detail}"
            );
        }
        assert!(matches!(L2dError::from(error), L2dError::Runtime { .. }));
        assert_eq!(
            std::fs::read(paths.store_path(name)).unwrap(),
            before,
            "{name} was changed by the refused open"
        );
        // The name stays taken.
        assert!(matches!(
            Store::create(&paths, name, VectorOrigin::without_release(&identity())),
            Err(StoreError::Exists { .. })
        ));
    }
}
