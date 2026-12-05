//! Tables on disk give the reduction they give in memory, also where the memory does
//! not admit a selection.

use super::*;

#[test]
fn tables_on_disk_give_the_reduction_they_give_in_memory() {
    let universe = oracle(&auth_entries(), ".log");
    let reference = reduce(options(&universe), false);
    assert_eq!(reference["a"]["counts"]["in"], 30);
    assert!(reference["d_rows"].as_array().unwrap().len() > 4);
    assert!(!reference["e_rows"].as_array().unwrap().is_empty());
    assert!(
        row_ids(reference["c_rows"].as_array().unwrap())
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    for (tables, index, batch_rows, dedup_set_texts) in [
        (
            TablePlacement::Disk,
            IndexPlacement::MemoryWhenAdmitted,
            None,
            None,
        ),
        (
            TablePlacement::Disk,
            IndexPlacement::Disk,
            Some(64),
            Some(20),
        ),
        (
            TablePlacement::Disk,
            IndexPlacement::Disk,
            Some(1_024),
            None,
        ),
        (
            TablePlacement::MemoryWhenAdmitted,
            IndexPlacement::Disk,
            Some(64),
            Some(20),
        ),
        (
            TablePlacement::MemoryWhenAdmitted,
            IndexPlacement::MemoryWhenAdmitted,
            Some(7),
            Some(3),
        ),
    ] {
        let outcome = reduce(
            HostOptions {
                tables,
                index,
                batch_rows,
                dedup_set_texts,
                ..options(&universe)
            },
            tables == TablePlacement::Disk,
        );
        assert_eq!(
            difference(&outcome, &reference, "outcome"),
            None,
            "{tables:?} {index:?} batch {batch_rows:?} set {dedup_set_texts:?}"
        );
    }
}

/// Requirement 6.2 without the host's switch: under a memory limit that does not
/// admit the states and scores of a selection beside its read of the source, the
/// selection goes to disk and completes with the membership it has in memory, where
/// task 1.2 refused it.
///
/// The limits are tried from below in steps of 256 KiB, each with a service of its
/// own over an archive of 300,000 originals, whose score tables take 1.3 MB and whose
/// disk form takes 0.3 MB. Long in a debug build:
///
/// `cargo test -j 4 -p l2d-triager --test service_tables -- --ignored --nocapture`
#[test]
#[ignore = "opens an archive of 300,000 originals at up to 48 memory limits"]
fn a_selection_the_memory_does_not_admit_goes_to_disk_and_completes() {
    const ORIGINALS: usize = 300_000;
    let entries: Vec<(String, Vec<String>)> = (0..3)
        .map(|entry| {
            let lines = (0..ORIGINALS / 3)
                .map(|line| format!("host-{entry} request {line} took {} ms", line * 7 % 1000))
                .collect();
            (format!("logs/host-{entry}.log"), lines)
        })
        .collect();
    let select = |host: &Host| -> Result<Value, String> {
        let opened = host.reply(
            "triager_open",
            json!({"v": 1, "source": {"ref": "private"}}),
        );
        let opened: Value = serde_json::from_str(&opened.json).unwrap();
        if opened["status"] == "error" {
            return Err(format!("open: {}", opened["error"]["message"]));
        }
        let selected = host.reply(
            "triager_select",
            json!({"v": 1, "scope": opened["snapshot"], "producer": {
                "kind": "score", "model": "sum", "top_k": 1000, "ties": "record_id_ascending"}}),
        );
        let selected: Value = serde_json::from_str(&selected.json).unwrap();
        if selected["status"] == "error" {
            return Err(format!("select: {}", selected["error"]["message"]));
        }
        Ok(selected)
    };
    let reference = select(&Host::new(&entries, HostOptions::default())).unwrap();
    assert_eq!(reference["cost"]["tables_on_disk"], false);
    assert_eq!(reference["counts"]["in"], 1000);

    let mut on_disk = None;
    for step in 0..48 {
        let usable = 12 * support::MIB + step * 256 * 1024;
        let host = Host::new(
            &entries,
            HostOptions {
                usable,
                ..HostOptions::default()
            },
        );
        match select(&host) {
            Err(refused) => {
                let shown: String = refused.chars().take(160).collect();
                eprintln!("usable {usable}: {shown}");
            }
            Ok(selected) => {
                eprintln!(
                    "usable {usable}: completed, tables on disk: {}, read again for disk: {}, \
                     archive scans {}, counted peak {}",
                    selected["cost"]["tables_on_disk"],
                    selected["cost"]["read_again_for_disk"],
                    selected["cost"]["archive_scans"],
                    selected["cost"]["server_counted_peak_bytes"]
                );
                // The first limit that completes does so on disk: in memory the
                // tables take a megabyte more than their disk form.
                assert_eq!(selected["cost"]["tables_on_disk"], true, "{usable}");
                // A read that was refused with the tables in memory is counted too.
                let again = selected["cost"]["read_again_for_disk"] == true;
                assert_eq!(selected["cost"]["archive_scans"], if again { 2 } else { 1 });
                assert_eq!(selected["revision"], reference["revision"]);
                assert_eq!(selected["counts"], reference["counts"]);
                assert_eq!(
                    selected["occurrence_counts"],
                    reference["occurrence_counts"]
                );
                on_disk = Some(usable);
                break;
            }
        }
    }
    let on_disk = on_disk.expect("no limit up to 24 MiB completed the selection");
    // A megabyte and a half above it the tables are admitted in memory again.
    let above = Host::new(
        &entries,
        HostOptions {
            usable: on_disk + 3 * support::MIB / 2,
            ..HostOptions::default()
        },
    );
    let in_memory = select(&above).unwrap();
    assert_eq!(in_memory["cost"]["tables_on_disk"], false);
    assert_eq!(in_memory["revision"], reference["revision"]);
}
