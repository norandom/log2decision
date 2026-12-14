//! Log selection and held-out metrics.
//! The expected pooled figures are calculated by hand.

use super::*;

// ---------------------------------------------------------------------------------------
// The logs of an evaluation
// ---------------------------------------------------------------------------------------

#[test]
fn unlabelled_logs_are_left_out_and_a_log_without_a_group_is_its_own_group() {
    let mut records = vec![
        record("/a", 1, false, 1),
        record("/a", 2, true, 2),
        record("/b", 3, true, 3),
        record("/b", 4, true, 4),
    ];
    records.push(LogRecord {
        label: Label::Unknown,
        ..record("/a", 5, false, 5)
    });
    records.push(LogRecord {
        group: None,
        ..record("/x", 6, false, 6)
    });
    records.push(LogRecord {
        group: None,
        ..record("/x", 7, false, 7)
    });
    let data = EvalLogs::new(&LogsFrame::from_records(&records).unwrap());
    assert_eq!(data.len(), 6);
    assert_eq!(data.unknown_left_out(), 1);
    assert_eq!(data.bad(), &[false, true, true, true, false, false]);
    assert_eq!(&data.groups()[..4], &["/a", "/a", "/b", "/b"]);
    assert_ne!(data.groups()[4], data.groups()[5], "each its own group");
    assert_eq!(data.group_counts().len(), 4);
    assert_eq!(data.group_counts()["/a"], (1, 1));
    assert_eq!(data.group_counts()["/b"], (0, 2));
    assert_eq!(
        data.mixed_groups(),
        ["/a".to_string()].into_iter().collect::<BTreeSet<_>>()
    );
}

// ---------------------------------------------------------------------------------------
// Pooling, calculated by hand
// ---------------------------------------------------------------------------------------

#[test]
fn the_figures_of_a_held_out_side_are_pooled_as_documented() {
    // /a holds both labels; /b only bad logs, /c only a good one.
    let groups = ["/a", "/a", "/a", "/a", "/b", "/b", "/c"];
    let bad = [true, false, true, false, true, true, false];
    let ratios = [0.9, 0.2, 0.6, 0.7, 0.8, 0.1, 0.3];
    let mixed: BTreeSet<String> = ["/a".to_string(), "/elsewhere".to_string()]
        .into_iter()
        .collect();
    let found = summarize(&groups, &bad, &ratios, &mixed, 0.5);

    // Overall: 4 bad, 3 good; the bad log wins 8 of the 12 pairs.
    assert_eq!(
        (found.overall.logs, found.overall.good, found.overall.bad),
        (7, 3, 4)
    );
    close(found.overall.roc_auc.unwrap(), 8.0 / 12.0);
    // Cross-endpoint: the logs of /a alone; 3 of 4 pairs.
    assert_eq!(
        (
            found.cross_endpoint.logs,
            found.cross_endpoint.good,
            found.cross_endpoint.bad
        ),
        (4, 2, 2)
    );
    close(found.cross_endpoint.roc_auc.unwrap(), 0.75);
    // From the top of /a: 0.9 bad (1/1), 0.7 good, 0.6 bad (2/3): 1/2 + 1/2 * 2/3.
    close(
        found.cross_endpoint.average_precision.unwrap(),
        0.5 + 1.0 / 3.0,
    );
    assert_eq!(
        found.per_endpoint.keys().collect::<Vec<_>>(),
        vec!["/a"],
        "only groups with both labels that are held out here"
    );
    assert_eq!(found.per_endpoint["/a"], found.cross_endpoint);

    // Single-label groups: reported apart, never in the cross-endpoint figure.
    let single = &found.single_label;
    assert_eq!(
        (single.groups, single.logs, single.good, single.bad),
        (2, 3, 1, 2)
    );

    // Budgets. Ranking: 0.9 0.8 0.7 | 0.6 | 0.3 0.2 0.1.
    let share = &found.budgets[0];
    assert_eq!((share.name.as_str(), share.budget), ("share", 3));
    close(share.recall.unwrap(), 2.0 / 4.0);
    close(share.cross_endpoint_recall.unwrap(), 1.0 / 2.0);
    close(share.single_label_share.unwrap(), 1.0 / 3.0);
    close(share.single_label_bad_share.unwrap(), 1.0 / 2.0);
    close(share.single_label_good_share.unwrap(), 0.0);
    let count = &found.budgets[1];
    assert_eq!((count.name.as_str(), count.budget), ("bad_count", 4));
    close(count.recall.unwrap(), 3.0 / 4.0);
    close(count.cross_endpoint_recall.unwrap(), 1.0);
    close(count.single_label_share.unwrap(), 1.0 / 3.0);
}

#[test]
fn a_held_out_side_with_one_label_has_counts_and_no_roc_auc() {
    let found = summarize(
        &["/b", "/b", "/d"],
        &[true, true, true],
        &[0.4, 0.4, 0.9],
        &BTreeSet::new(),
        0.34,
    );
    assert_eq!(found.overall.roc_auc, None);
    assert_eq!(found.overall.average_precision, None);
    assert_eq!(found.cross_endpoint.logs, 0);
    assert_eq!(found.cross_endpoint.roc_auc, None);
    assert!(found.per_endpoint.is_empty());
    assert_eq!(found.single_label.groups, 2);
    assert_eq!(found.single_label.bad, 3);
    // A budget of one log: the 0.9. No good log among the single-label ones.
    assert_eq!(found.budgets[0].budget, 1);
    close(found.budgets[0].single_label_share.unwrap(), 1.0 / 3.0);
    assert_eq!(found.budgets[0].single_label_good_share, None);
    assert_eq!(found.budgets[0].cross_endpoint_recall, None);
}
