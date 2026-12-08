//! Result parts: parts hold the rows and the table names them, the same rows give the
//! same bytes and rows hash however they are cut, unfit parts are not written, the work
//! directory and the free disk are checked, and the manifest is written once and whole.

use super::*;

// --- Parts ---------------------------------------------------------------------------------

#[test]
fn parts_hold_the_rows_and_the_table_names_them() {
    let scratch = Scratch::new("parts");
    let dir = WorkDir::create(&scratch.path("run")).unwrap();
    let table = write_table(&dir, 10, &[4, 4, 9]);

    // The empty frame between 4 and 4 writes no file.
    assert_eq!(table.name, "scores");
    assert_eq!(table.rows, 10);
    let files: Vec<&str> = table.parts.iter().map(|part| part.file.as_str()).collect();
    assert_eq!(
        files,
        [
            "scores-000000.parquet",
            "scores-000001.parquet",
            "scores-000002.parquet"
        ]
    );
    assert_eq!(listing(dir.path()), files);
    let names: Vec<(&str, &str)> = table
        .columns
        .iter()
        .map(|column| (column.name.as_str(), column.dtype.as_str()))
        .collect();
    assert_eq!(
        names,
        [
            ("row", "u64"),
            ("text", "str"),
            ("count", "u32"),
            ("ratio", "f32"),
            ("flag", "bool")
        ]
    );

    let mut from = 0;
    for part in &table.parts {
        let path = dir.path().join(&part.file);
        assert_eq!(part.bytes, std::fs::metadata(&path).unwrap().len());
        assert_eq!(part.sha256, file_sha256(&path));
        let read = read_part(&path).unwrap();
        assert_eq!(read.height() as u64, part.rows);
        assert!(read.equals_missing(&rows(from, from + part.rows)));
        from += part.rows;
    }
    assert_eq!(from, 10);
    assert_eq!(
        table.bytes(),
        table.parts.iter().map(|part| part.bytes).sum::<u64>()
    );
}

#[test]
fn the_same_rows_give_the_same_bytes_and_one_rows_hash_however_they_are_cut() {
    let scratch = Scratch::new("deterministic");
    let table_in = |name: &str, cuts: &[u64]| {
        let dir = WorkDir::create(&scratch.path(name)).unwrap();
        (write_table(&dir, 1_000, cuts), dir)
    };
    let (first, first_dir) = table_in("first", &[300, 650]);
    let (second, second_dir) = table_in("second", &[300, 650]);
    let (whole, _) = table_in("whole", &[]);
    let (single, _) = table_in("single", &(1..1_000).collect::<Vec<u64>>());

    // The same frames: the same files, byte for byte.
    assert_eq!(first, second);
    for part in &first.parts {
        assert_eq!(
            std::fs::read(first_dir.path().join(&part.file)).unwrap(),
            std::fs::read(second_dir.path().join(&part.file)).unwrap()
        );
    }
    // Other cuts: other files, the same rows hash.
    assert_eq!(whole.parts.len(), 1);
    assert_eq!(single.parts.len(), 1_000);
    assert_eq!(whole.rows_sha256, first.rows_sha256);
    assert_eq!(single.rows_sha256, first.rows_sha256);
    assert_ne!(whole.parts[0].sha256, first.parts[0].sha256);

    // Other rows, another order, another value: another rows hash.
    let other = |frames: Vec<DataFrame>| {
        let dir = WorkDir::create(&scratch.path(&format!("other-{}", frames.len()))).unwrap();
        let mut writer = PartWriter::new(&dir, "scores").unwrap();
        for mut frame in frames {
            writer.write(&mut frame).unwrap();
        }
        writer.finish().rows_sha256
    };
    assert_ne!(other(vec![rows(0, 999)]), first.rows_sha256);
    assert_ne!(
        other(vec![rows(500, 1_000), rows(0, 500)]),
        first.rows_sha256
    );
    let mut changed = rows(0, 1_000);
    changed
        .with_column(Column::new(
            "flag".into(),
            (0..1_000u64).map(|row| row % 3 == 1).collect::<Vec<bool>>(),
        ))
        .unwrap();
    assert_ne!(
        other(vec![changed, rows(0, 0), rows(0, 0)]),
        first.rows_sha256
    );
}

#[test]
fn a_part_with_other_columns_or_an_unknown_type_is_not_written() {
    let scratch = Scratch::new("columns");
    let dir = WorkDir::create(&scratch.path("run")).unwrap();
    let mut writer = PartWriter::new(&dir, "scores").unwrap();
    writer.write(&mut rows(0, 3)).unwrap();
    let mut fewer = rows(3, 6).drop("flag").unwrap();
    let error = writer.write(&mut fewer).unwrap_err();
    assert!(matches!(error, L2dError::Runtime { .. }), "{error}");

    let mut signed = DataFrame::new(vec![Column::new("value".into(), vec![1i64, 2, 3])]).unwrap();
    let mut other = PartWriter::new(&dir, "other").unwrap();
    let error = other.write(&mut signed).unwrap_err();
    assert!(error.to_string().contains("i64"), "{error}");
    assert_eq!(listing(dir.path()), ["scores-000000.parquet"]);

    for name in ["", "Scores", "a/b", "..", "a b", "a.b"] {
        assert!(
            matches!(
                PartWriter::new(&dir, name),
                Err(L2dError::InvalidInput { .. })
            ),
            "{name}"
        );
    }
}

#[test]
fn a_work_directory_that_holds_something_is_refused_and_left_alone() {
    let scratch = Scratch::new("workdir");
    // Absent, with absent parents: created. Empty: taken.
    let fresh = scratch.path("a/b/run");
    let dir = WorkDir::create(&fresh).unwrap();
    assert!(fresh.is_dir());
    assert_eq!(dir.path(), fresh);
    WorkDir::create(&fresh).unwrap();

    std::fs::write(fresh.join("notes.txt"), b"mine").unwrap();
    let error = WorkDir::create(&fresh).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    assert!(
        error.to_string().contains("not an empty directory"),
        "{error}"
    );
    assert_eq!(std::fs::read(fresh.join("notes.txt")).unwrap(), b"mine");

    let file = scratch.write("plain.txt", b"x");
    let error = WorkDir::create(&file).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    assert_eq!(std::fs::read(&file).unwrap(), b"x");
}

#[test]
fn too_little_free_disk_space_is_refused_with_both_figures() {
    let scratch = Scratch::new("disk");
    let dir = WorkDir::create(&scratch.path("run")).unwrap();
    let needed = [
        ("the result parts", 3 * MIB),
        ("deduplication on disk", 5 * MIB),
    ];
    dir.require_free_of(8 * MIB, &needed).unwrap();
    let error = dir.require_free_of(8 * MIB - 1, &needed).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    let text = error.to_string();
    for figure in [
        "8388608 bytes",
        "8388607 bytes",
        "3145728 bytes",
        "5242880 bytes",
        "the result parts",
        "deduplication on disk",
        "nothing was read",
    ] {
        assert!(text.contains(figure), "{figure}: {text}");
    }

    // The figure of the operating system: something is free where the tests run, and
    // not more than any disk holds.
    let free = free_disk_bytes(dir.path()).unwrap();
    assert!(free > 0 && free < 1 << 60, "{free}");
    assert!(dir.require_free(&[("a part", 1)]).unwrap() > 0);
    let error = dir.require_free(&[("a part", u64::MAX)]).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
}

#[test]
fn the_manifest_is_written_once_and_whole() {
    let scratch = Scratch::new("manifest");
    let dir = WorkDir::create(&scratch.path("run")).unwrap();
    let table = write_table(&dir, 5, &[2]);
    let path = write_manifest(&dir, &serde_json::json!({ "tables": [table] })).unwrap();
    assert_eq!(path, dir.path().join(MANIFEST_FILE));
    let read: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let back: PartTable = serde_json::from_value(read["tables"][0].clone()).unwrap();
    assert_eq!(back, table);
    assert_eq!(
        listing(dir.path()),
        [
            "manifest.json",
            "scores-000000.parquet",
            "scores-000001.parquet"
        ]
    );
    let before = std::fs::read(&path).unwrap();
    let error = write_manifest(&dir, &serde_json::json!({})).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    assert_eq!(std::fs::read(&path).unwrap(), before);
}
