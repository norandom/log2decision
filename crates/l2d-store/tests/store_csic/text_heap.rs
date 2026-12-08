//! SQLite's heap for long texts, measured on request: what an open connection keeps
//! after one long text, and the peak when one long text is added among 200 short ones;
//! with the texts in which no trigram repeats.

use super::*;

/// What an open connection keeps after it indexed one long text, and what each means
/// of release gives back: the figures behind the release at the end of every add.
///
/// The first columns are a plain connection that writes one row as the store does and
/// releases nothing: the store before the fix. The last columns are the store.
#[test]
#[ignore = "retained-memory measurement; run in release mode on request"]
fn retained_memory_measured() {
    let one = alone();
    println!(
        "text                 | plain connection, MiB in use: after commit | after shrink_memory \
         | after statement cache flush | after close || store, MiB: after the add | says it \
         retains | peak of a later short add | share that add held"
    );
    let no_repeat = no_repeat_text((1 << 19) + 64);
    let cases: [(&str, String); 6] = [
        ("log-like 1 MiB", long_text(Kind::Realistic, 1 << 20, 1)),
        ("random ASCII 1 MiB", long_text(Kind::Noisy, 1 << 20, 1)),
        ("two-byte 1 MiB", long_text(Kind::Distinct, 1 << 20, 1)),
        ("no repeat 2^19+64", no_repeat),
        ("random ASCII 256 KiB", long_text(Kind::Noisy, 256 << 10, 1)),
        ("short texts only", String::from("GET /a?x=1")),
    ];
    let mut failures = Vec::new();
    for (label, text) in &cases {
        // The plain connection.
        let scratch = Scratch::new(&one, "retained-plain");
        let paths = scratch.paths();
        drop(Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap());
        assert_eq!(one.sqlite_used(), 0);
        let connection =
            Connection::open_with_flags(paths.store_path("s"), OpenFlags::SQLITE_OPEN_READ_WRITE)
                .unwrap();
        connection
            .pragma_update(
                None,
                "cache_size",
                -((l2d_store::CACHE_BYTES / 1024) as i64),
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO logs (id, text, source, occurrences, label, group_key, truncated, \
                 text_longer_than_input, empty, vector, encoder_revision) \
                 VALUES ('x', ?1, 's', 1, 'good', NULL, 0, 0, 0, ?2, 'r')",
                rusqlite::params![text, vec![0u8; 32]],
            )
            .unwrap();
        let after_commit = one.sqlite_used();
        connection.execute_batch("PRAGMA shrink_memory").unwrap();
        let after_shrink = one.sqlite_used();
        connection.flush_prepared_statement_cache();
        let after_flush = one.sqlite_used();
        drop(connection);
        let after_close = one.sqlite_used();
        drop(scratch);

        // The store.
        let scratch = Scratch::new(&one, "retained-store");
        let paths = scratch.paths();
        let mut store =
            Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap();
        let mut budget = roomy_budget();
        let logs = LogsFrame::from_records(&[LogRecord {
            text: text.clone(),
            label: Label::Good,
            group: None,
            first_position: 1,
            occurrences: 1,
        }])
        .unwrap();
        store
            .add_with(
                &rows_of(&logs, "long", 8),
                VectorOrigin::without_release(&identity(8)),
                &mut budget,
            )
            .expect("the text is added");
        let idle = one.sqlite_used();
        let retains = store.retained_bytes();
        let (later, taken) = measure(&one, || {
            store.add_with(
                &short_rows("later"),
                VectorOrigin::without_release(&identity(8)),
                &mut budget,
            )
        });
        let later = later.expect("the short texts are added");
        drop(store);
        println!(
            "{label:20} | {:42.2} | {:19.2} | {:27.2} | {:11.2} || {:26.2} | {:15.2} | {:25.2} | {:.2}",
            after_commit as f64 / MIB,
            after_shrink as f64 / MIB,
            after_flush as f64 / MIB,
            after_close as f64 / MIB,
            idle as f64 / MIB,
            retains as f64 / MIB,
            taken.sqlite_bytes as f64 / MIB,
            later.held_bytes as f64 / MIB,
        );
        assert_eq!(after_close, 0);
        // The whole table is printed before anything fails.
        if idle > retains || retains > IDLE_BYTES {
            failures.push(format!(
                "{label}: {idle} bytes in use after the add, the store says {retains}"
            ));
        }
        if taken.sqlite_bytes > later.held_bytes {
            failures.push(format!(
                "{label}: the later add took {} bytes and held {}",
                taken.sqlite_bytes, later.held_bytes
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The De Bruijn sequence B(k, 3) as symbol numbers: every triple of `k` symbols once,
/// read cyclically (the standard recursive construction from Lyndon words).
fn de_bruijn(k: usize) -> Vec<usize> {
    fn extend(t: usize, p: usize, k: usize, word: &mut [usize; 4], out: &mut Vec<usize>) {
        if t > 3 {
            if 3 % p == 0 {
                out.extend_from_slice(&word[1..=p]);
            }
        } else {
            word[t] = word[t - p];
            extend(t + 1, p, k, word, out);
            for symbol in word[t - p] + 1..k {
                word[t] = symbol;
                extend(t + 1, t, k, word, out);
            }
        }
    }
    let mut out = Vec::with_capacity(k * k * k);
    extend(1, 1, k, &mut [0; 4], &mut out);
    out
}

/// A text with `trigrams` trigrams of which none repeats, also after case folding: the
/// worst case for the text index. Single-byte characters for as long as there are new
/// trigrams of them (101 symbols, 1,030,301 trigrams), then two-byte letters without
/// case (at most 32,766 more).
fn no_repeat_text(trigrams: usize) -> String {
    let ascii = de_bruijn(101);
    let symbol = |digit: usize| {
        let byte = 1 + digit as u8;
        char::from(if byte >= b'A' { byte + 26 } else { byte })
    };
    let from_ascii = trigrams.min(ascii.len());
    let mut text = String::with_capacity(trigrams + 2);
    // n + 2 symbols in a row give n trigrams; the sequence is cyclic.
    for index in 0..from_ascii + 2 {
        text.push(symbol(ascii[index % ascii.len()]));
    }
    if trigrams > from_ascii {
        let more = trigrams - from_ascii;
        let letters = de_bruijn(32);
        assert!(
            more + 2 <= letters.len(),
            "no more than 32,766 further trigrams"
        );
        for digit in &letters[..more + 2] {
            text.push(char::from_u32(0x620 + *digit as u32).expect("an Arabic letter"));
        }
    }
    text
}

/// SQLite's heap against the length of the longest text, for the three kinds of text:
/// the table behind `ADD_TEXT_FACTOR` and `MAX_TEXT_BYTES`.
#[test]
#[ignore = "long-text measurement; run in release mode on request"]
fn long_texts_measured() {
    let one = alone();
    const KIB: usize = 1024;
    let longest = usize::try_from(MAX_TEXT_BYTES).unwrap();
    // One long text of each length up to the longest that is stored, and sixteen texts
    // of a mebibyte: what one long text takes is given back before the next.
    let ladder: Vec<(usize, usize)> = [
        400,
        4 * KIB,
        16 * KIB,
        64 * KIB,
        256 * KIB,
        KIB * KIB,
        4 * KIB * KIB,
        8 * KIB * KIB,
        16 * KIB * KIB,
        32 * KIB * KIB,
        64 * KIB * KIB,
    ]
    .into_iter()
    .filter(|bytes| *bytes <= longest)
    .map(|bytes| (bytes, 1))
    .chain([(KIB * KIB, 16)])
    .collect();
    println!(
        "kind      | long texts | text bytes | SQLite peak MiB | own share MiB | peak / share | \
         peak bytes per text byte | seconds"
    );
    for kind in [Kind::Realistic, Kind::Noisy, Kind::Distinct, Kind::Counting] {
        for &(bytes, count) in &ladder {
            let rows = rows_with_long_texts(kind, bytes, count);
            let scratch = Scratch::new(&one, "long");
            let paths = scratch.paths();
            let mut store =
                Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap();
            let mut budget = roomy_budget();
            let started = Instant::now();
            let (report, taken) = measure(&one, || {
                store.add_with(
                    &rows,
                    VectorOrigin::without_release(&identity(8)),
                    &mut budget,
                )
            });
            let seconds = started.elapsed().as_secs_f64();
            let report = report.expect("the rows are added");
            drop(store);
            println!(
                "{:9} | {count:10} | {bytes:10} | {:15.1} | {:13.1} | {:12.2} | {:24.1} | {seconds:.2}",
                format!("{kind:?}"),
                taken.sqlite_bytes as f64 / MIB,
                report.held_bytes as f64 / MIB,
                taken.sqlite_bytes as f64 / report.held_bytes as f64,
                taken.sqlite_bytes as f64 / bytes as f64,
            );
            assert!(
                taken.sqlite_bytes <= report.held_bytes,
                "{kind:?}, {count} texts of {bytes} bytes: SQLite took {} bytes; the add held \
                 {} of the budget",
                taken.sqlite_bytes,
                report.held_bytes
            );
        }
    }

    // The worst case: texts in which no trigram repeats, just below and just above a
    // power of two of trigrams. The index doubles its table when the trigrams of a text
    // pass a power of two, so the heap steps up just above one; the ladder of round
    // lengths above stops just short of each step.
    let mut worst: f64 = 0.0;
    for (trigrams, count) in [
        ((1usize << 14) + 64, 1usize),
        ((1 << 16) - 64, 1),
        ((1 << 16) + 64, 1),
        ((1 << 18) - 64, 1),
        ((1 << 18) + 64, 1),
        ((1 << 19) - 64, 1),
        ((1 << 19) + 64, 1),
        (1_030_301, 1),
        ((1 << 18) + 64, 8),
    ] {
        let text = no_repeat_text(trigrams);
        let bytes = text.len();
        let mut records: Vec<LogRecord> = (0..200u64)
            .map(|index| LogRecord {
                text: format!("GET /short/{index}"),
                label: Label::Good,
                group: None,
                first_position: index + 1,
                occurrences: 1,
            })
            .collect();
        for index in 0..count {
            records.push(LogRecord {
                // The same trigrams in each, and a different text.
                text: format!("{text}{index}"),
                label: Label::Bad,
                group: None,
                first_position: 201 + index as u64,
                occurrences: 1,
            });
        }
        let rows = rows_of(&LogsFrame::from_records(&records).unwrap(), "long", 8);
        drop(records);
        let scratch = Scratch::new(&one, "long");
        let paths = scratch.paths();
        let mut store =
            Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap();
        let mut budget = roomy_budget();
        let started = Instant::now();
        let (report, taken) = measure(&one, || {
            store.add_with(
                &rows,
                VectorOrigin::without_release(&identity(8)),
                &mut budget,
            )
        });
        let seconds = started.elapsed().as_secs_f64();
        let report = report.expect("the rows are added");
        drop(store);
        let used = taken.sqlite_bytes as f64 / report.held_bytes as f64;
        worst = worst.max(used);
        println!(
            "NoRepeat  | {count:10} | {bytes:10} | {:15.1} | {:13.1} | {used:12.2} | {:24.1} | {seconds:.2}",
            taken.sqlite_bytes as f64 / MIB,
            report.held_bytes as f64 / MIB,
            taken.sqlite_bytes as f64 / bytes as f64,
        );
        assert!(
            taken.sqlite_bytes <= report.held_bytes,
            "{count} texts of {trigrams} trigrams without a repeat: SQLite took {} bytes; \
             the add held {} of the budget",
            taken.sqlite_bytes,
            report.held_bytes
        );
    }
    println!("the most that was used of a share held, texts without a repeat: {worst:.3}");
}
