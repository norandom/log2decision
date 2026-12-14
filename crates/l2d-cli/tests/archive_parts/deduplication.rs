//! Check disk deduplication and scoring
//! with a bounded memory budget.

use super::*;

#[test]
fn deduplication_on_disk_gives_the_counts_of_one_at_a_time() {
    let scratch = Scratch::new("at-once-disk");
    // 300,000 distinct lines, each twice, over four entries.
    let lines = 300_000u32;
    let mut parts = [String::new(), String::new(), String::new(), String::new()];
    for line in 0..lines {
        let half = (line >= lines / 2) as usize;
        parts[half].push_str(&format!("line {line}\n"));
        parts[2 + half].push_str(&format!("line {}\n", lines - 1 - line));
    }
    let path = scratch.write(
        "many.zip",
        &archive(&[
            ("a.log", parts[0].as_bytes()),
            ("b.log", parts[1].as_bytes()),
            ("c.log", parts[2].as_bytes()),
            ("d.log", parts[3].as_bytes()),
        ]),
    );
    let ingest = |limit: &str, at_once: &str| {
        let mut args = vec!["ingest", "--input", &path, "--entries-at-once", at_once];
        if !limit.is_empty() {
            args.splice(0..0, ["--memory-limit", limit]);
        }
        scratch.json(&args)
    };
    let on_disk = |document: &Value| document["work"]["deduplication"]["on_disk"] == true;
    // What the readers of `at_once` entries and the fixed memory of a batch need before
    // the first record, as the refusal under the smallest limit that reads at all (the
    // fixed memory of a batch and its smallest rows) states it. The limits below are
    // that plus a room for the set, so they follow the readers' size.
    let needs = |at_once: &str| {
        let tight = (PROCESS_BASELINE_BYTES + 4 * MIB + 256 * 1024).to_string();
        let line = scratch.fails(
            &[
                "--memory-limit",
                &tight,
                "ingest",
                "--input",
                &path,
                "--entries-at-once",
                at_once,
            ],
            4,
        );
        let before = line
            .split(" bytes) before its next record")
            .next()
            .filter(|before| before.len() < line.len())
            .unwrap_or_else(|| panic!("{line}"));
        let bytes = before.rsplit('(').next().unwrap().parse::<u64>().unwrap();
        assert!(line.contains("stopped after 0 records"), "{line}");
        bytes
    };
    let (one_needs, two_need) = (needs("1"), needs("2"));
    assert!(two_need > one_needs, "{two_need} {one_needs}");
    // 8 MiB beside what the readers need: too little for the set of 300,000 texts (its
    // growth to them takes 16.5 MiB), enough for the smallest batch and the buffers of
    // deduplication on disk. So both go to disk, whatever the readers take.
    let room = |needs: u64| (PROCESS_BASELINE_BYTES + needs + 8 * MIB).to_string();
    let reference = ingest("", "1");
    assert!(reference.get("work").is_none(), "in memory: {reference}");
    assert_eq!(reference["input"]["distinct_texts"], lines);
    assert_eq!(reference["input"]["records"], 2 * lines);
    let one = ingest(&room(one_needs), "1");
    assert!(on_disk(&one), "{one}");
    let several = ingest(&room(two_need), "2");
    assert!(on_disk(&several), "{several}");
    assert_eq!(several["memory"]["operations"][0]["entries_at_once"], 2);
    assert_eq!(one["input"], reference["input"]);
    assert_eq!(several["input"], reference["input"]);
    // Under the limit that sent two entries at once to disk, one at a time has the
    // room the second reader took and keeps the set in memory.
    let beside_one = ingest(&room(two_need), "1");
    assert!(beside_one.get("work").is_none(), "{beside_one}");
    assert_eq!(beside_one["input"], reference["input"]);
    assert!(!scratch.path("project").join("work").exists());
}

#[test]
fn an_archive_whose_texts_outgrow_the_memory_limit_is_scored_with_deduplication_on_disk() {
    let scratch = Scratch::new("outgrown");
    // 300,000 distinct lines, each twice: the second time in another entry, in reverse.
    let lines = 300_000u32;
    let mut forward = String::new();
    let mut backward = String::new();
    for line in 0..lines {
        forward.push_str(&format!("line {line}\n"));
        backward.push_str(&format!("line {}\n", lines - 1 - line));
    }
    let path = scratch.write(
        "many.zip",
        &archive(&[
            ("forward.log", forward.as_bytes()),
            ("backward.log", backward.as_bytes()),
        ]),
    );
    const LIMIT: &str = "50MB";

    // `ingest` reads it under this limit on disk as well (task 1.20) and leaves
    // nothing behind.
    let ingested = scratch.json(&["--memory-limit", LIMIT, "ingest", "--input", &path]);
    assert_eq!(ingested["work"]["deduplication"]["on_disk"], true);
    assert!(!scratch.path("project").join("work").exists());

    // Scoring it completes under the same limit, on disk, with the rows of a run that
    // has room for the whole set.
    let short = scratch.score(&path, "short", &["--memory-limit", LIMIT]);
    let roomy = scratch.score(&path, "roomy", &["--memory-limit", "2GB"]);
    let dedup = &short["parts"]["deduplication"];
    assert_eq!(dedup["on_disk"], true, "{dedup}");
    let in_memory = dedup["set_texts"].as_u64().unwrap();
    assert!(in_memory > 0 && in_memory < u64::from(lines), "{dedup}");
    assert_eq!(
        dedup["spilled_distinct"].as_u64().unwrap() + in_memory,
        u64::from(lines)
    );
    assert_eq!(roomy["parts"]["deduplication"]["on_disk"], false);
    // The disk for deduplication is asked for at the freeze, and only then: the run in
    // memory was checked for its parts and the most its key file can take under its
    // memory limit (remediation and review round 2 of task 1.20); the run on disk, at
    // its freeze, for deduplication with the parts again beside it.
    let unpacked = (forward.len() + backward.len()) as u64;
    let dedup_estimate = unpacked + 32 * (unpacked / 6);
    let estimated = |document: &Value| document["parts"]["disk_estimated_bytes"].as_u64().unwrap();
    let parts = estimated(&short) - dedup_estimate;
    let roomy_limit = roomy["memory"]["limit_bytes"].as_u64().unwrap();
    assert_eq!(
        estimated(&roomy),
        parts + most_key_file_bytes(roomy_limit),
        "{} {}",
        short["parts"],
        roomy["parts"]
    );
    assert_eq!(ingested["work"]["disk_estimated_bytes"], dedup_estimate);
    assert_eq!(short["scored"], lines);
    assert_eq!(short["input"]["distinct_texts"], lines);
    assert_eq!(short["input"]["records"], 2 * lines);
    assert_eq!(rows_hashes(&short), rows_hashes(&roomy));
    // The counts of `ingest` and of `baseline score`, on disk and in memory.
    assert_eq!(ingested["input"], short["input"]);
    assert_eq!(ingested["input"], roomy["input"]);

    let rows = scored(&scratch.path("short"));
    assert_eq!(rows.len(), lines as usize);
    let mut by_ratio: BTreeMap<u32, u32> = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.text, format!("line {index}"));
        assert_eq!(
            (row.entry, row.line, row.occurrences),
            (0, index as u64 + 1, 2)
        );
        *by_ratio.entry(row.ratio.to_bits()).or_default() += 1;
    }
    assert!(by_ratio.len() > 1, "the texts are scored one by one");
}
