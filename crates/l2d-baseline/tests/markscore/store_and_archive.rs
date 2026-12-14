//! Section An archive and a store, with its banner: a mark set of an archive is fitted
//! with the host of each entry as group key, settable by a pattern, and a mark set of a
//! store fits the same model as the same logs of a file. `FixtureStore` and its
//! inherent and `MarkStore` impls are in `main.rs`.

use super::*;

// ---------------------------------------------------------------------------------------
// An archive and a store
// ---------------------------------------------------------------------------------------

#[test]
fn an_archive_mark_set_is_fitted_with_the_host_of_each_entry_as_group_key() {
    let scratch = Scratch::new("archive");
    let mut web = Vec::new();
    let mut mail = Vec::new();
    for n in 0..20 {
        web.push(format!("GET /index.php?id={n}"));
        mail.push(format!("postfix/smtpd[{n}]: connect from client{n}"));
        if n % 3 == 0 {
            web.push(format!("GET /index.php?id={n}'+OR+1=1--"));
            mail.push(format!(
                "postfix/smtpd[{n}]: warning: ' OR 1=1-- from client{n}"
            ));
        }
    }
    let path = scratch.archive(
        "testbed.zip",
        &[
            ("gather/webserver/logs/access.log", &web),
            ("gather/mail/logs/mail.log", &mail),
            ("README.txt", &["notes".to_string()]),
        ],
    );
    let zip_settings = ZipInputSettings::default();
    let mut budget = budget();
    let set = MarkSet::mark_archive(
        "or",
        Label::Bad,
        regex("OR 1=1|OR\\+1=1"),
        &path,
        &zip_settings,
        &mut budget,
    )
    .unwrap()
    .0;
    assert_eq!(set.count(), 14);
    let held_before = budget.held_bytes();
    let fit = fit_from_marks(
        &set,
        None,
        RedactionInput::Archive {
            path: &path,
            settings: &zip_settings,
        },
        &settings(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(fit.group_key, GroupKeyRule::ArchiveHost);
    assert!(fit.group_key.name().contains("host"));
    assert_eq!((fit.counts.marked, fit.counts.other), (14, 41));
    let mut groups: Vec<Option<String>> = fit.logs.records().map(|r| r.group).collect();
    groups.sort();
    groups.dedup();
    assert_eq!(
        groups,
        vec![
            None,
            Some("mail".to_string()),
            Some("webserver".to_string())
        ]
    );
    assert!(fit.archive.is_some());
    assert_eq!(budget.held_bytes(), held_before);

    // The group key is settable: a pattern over the text.
    let by_pattern = MarkFitSettings {
        group_key: Some(GroupKeyRule::Pattern {
            pattern: r"^(\S+)".into(),
        }),
        ..settings()
    };
    let fit = fit_from_marks(
        &set,
        None,
        RedactionInput::Archive {
            path: &path,
            settings: &zip_settings,
        },
        &by_pattern,
        &mut budget,
    )
    .unwrap();
    assert!(fit.group_key.name().contains(r"^(\S+)"));
    assert!(
        fit.logs
            .records()
            .any(|r| r.group.as_deref() == Some("GET"))
    );
}

#[test]
fn a_store_mark_set_fits_the_same_model_as_the_same_logs_of_a_file() {
    let (logs, summary, mut budget) = read_fixture();
    let store = FixtureStore::new(&texts(&logs));
    let on_file = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    let on_store = MarkSet::mark_store(
        "attacks",
        Label::Bad,
        regex(SQL_INJECTION),
        &store,
        &mut budget,
    )
    .unwrap();
    let file_fit = fit_from_marks(
        &on_file,
        None,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut budget,
    )
    .unwrap();
    let store_fit = fit_from_marks(
        &on_store,
        None,
        RedactionInput::Store(&store),
        &settings(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(store_fit.counts.marked, file_fit.counts.marked);
    assert_eq!(store_fit.counts.other, file_fit.counts.other);
    let bits = |scorer: &BaselineScorer| -> Vec<u64> {
        scorer.weights().iter().map(|w| w.to_bits()).collect()
    };
    assert_eq!(bits(&store_fit.scorer), bits(&file_fit.scorer));
    // The marks differ in kind, so the revisions do.
    assert_ne!(store_fit.scorer.revision(), file_fit.scorer.revision());
    // A store has no group keys by default.
    assert_eq!(store_fit.group_key, GroupKeyRule::None);
    assert!(store_fit.logs.records().all(|r| r.group.is_none()));
}
