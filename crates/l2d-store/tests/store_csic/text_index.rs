//! What the text index takes by itself (remediation of task 1.9), measured on request:
//! SQLite's heap by the pieces it is given, and how many logs it leaves to be read.

use super::*;

// ---------------------------------------------------------------------------------------
// What the text index takes by itself (remediation of task 1.9)
// ---------------------------------------------------------------------------------------

/// SQLite's heap peak for one `MATCH` of `pieces` on the store file `path`, through a
/// plain connection: `(rows matched, peak bytes)`.
fn raw_match(one: &Alone, path: &Path, pieces: &[&str]) -> (i64, u64) {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let query = pieces
        .iter()
        .map(|piece| format!("\"{}\"", piece.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" AND ");
    let (rows, taken) = measure(one, || {
        connection
            .query_row(
                "SELECT count(*) FROM logs_fts CROSS JOIN logs ON logs.seq = logs_fts.rowid \
                 WHERE logs_fts MATCH ?1",
                [&query],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    });
    (rows, taken.sqlite_bytes)
}

/// The heap of the text index for the pieces of a phrase, by the length and kind of
/// the longest stored text and by the characters given to the index: the figures
/// behind `INDEX_TEXT_FACTOR`. First raw SQL, so that pieces of any length can be
/// tried; then every kind and length through the store, in every way of searching,
/// asserting that each search stays within what it held.
#[test]
#[ignore = "index-piece measurement; run in release mode on request"]
fn index_piece_memory_measured() {
    let one = alone();
    type Make = Box<dyn Fn(usize) -> String>;
    let kinds: [(&str, Make); 7] = [
        ("one character", Box::new(|bytes| repeated("a", bytes))),
        ("cycle of 2", Box::new(|bytes| repeated("ab", bytes))),
        ("cycle of 3", Box::new(|bytes| repeated("abc", bytes))),
        (
            "cycle of 16",
            Box::new(|bytes| repeated("0123456789abcdef", bytes)),
        ),
        (
            "one two-byte character",
            Box::new(|bytes| repeated("ä", bytes)),
        ),
        (
            "log-like",
            Box::new(|bytes| long_text(Kind::Realistic, bytes, 1)),
        ),
        (
            "random ASCII",
            Box::new(|bytes| long_text(Kind::Noisy, bytes, 1)),
        ),
    ];
    let longest = usize::try_from(MAX_TEXT_BYTES).unwrap();
    // Up to the longest text a store takes; just below it as well, because the
    // buffers of the index double at a power of two.
    let lengths = [64 << 10, 256 << 10, longest - 16, longest];
    let mut worst_rate = 0.0f64;
    let mut worst_share = 0.0f64;
    println!(
        "raw: heap peak in MiB (and what the long text adds, in bytes per byte of it and per \
         character given to the index)"
    );
    for (kind, make) in &kinds {
        for bytes in lengths {
            let scratch = Scratch::new(&one, "piece-memory");
            let text = make(bytes);
            let store = store_with_long_text(&scratch, "s", &text);
            let path = scratch.paths().store_path("s");
            // What a match that does not touch the long text takes: the connection and
            // its readers. The rates are of what the long text adds to that.
            let (_, base) = raw_match(&one, &path, &["/short/"]);
            let mut line = format!("{kind:24} {bytes:8} B:");
            for chars in [3usize, 4, 6, 8, 12, 16, 32] {
                let end = text
                    .char_indices()
                    .nth(chars)
                    .map_or(text.len(), |(at, _)| at);
                let (rows, peak) = raw_match(&one, &path, &[&text[..end]]);
                assert!(rows >= 1);
                let rate = peak.saturating_sub(base) as f64 / (bytes as f64 * chars as f64);
                // The store gives the index no piece longer than this.
                if chars <= l2d_store::INDEX_PIECE_CHARS {
                    worst_rate = worst_rate.max(rate);
                }
                line.push_str(&format!(" {chars}: {:.1} ({rate:.2})", peak as f64 / MIB));
            }
            // Several pieces at once: two, three and four pieces of four characters.
            let end = text.char_indices().nth(4).map_or(text.len(), |(at, _)| at);
            let piece = &text[..end];
            for count in [2usize, 3, 4] {
                let (_, peak) = raw_match(&one, &path, &vec![piece; count]);
                let rate = peak.saturating_sub(base) as f64 / (bytes as f64 * (4 * count) as f64);
                worst_rate = worst_rate.max(rate);
                line.push_str(&format!(" {count}x4: {:.1} ({rate:.2})", peak as f64 / MIB));
            }
            println!("{line}");

            // Through the store: what a search holds covers it.
            for (what, filter) in phrase_filters(&text) {
                let what = format!("  {kind}, {bytes} B, {what}");
                worst_share =
                    worst_share.max(assert_phrase_search_within(&one, &what, &store, &filter));
            }
            drop(store);
            assert_eq!(one.sqlite_used(), 0);
        }
    }
    println!(
        "raw, pieces as the store gives them (up to four characters, up to four pieces): the \
         long text adds at most {worst_rate:.2} bytes per byte of it and per character given to \
         the index (held: {INDEX_TEXT_FACTOR})"
    );
    println!("through the store: the most SQLite took of what a search held: {worst_share:.2}");
    assert!(worst_rate <= INDEX_TEXT_FACTOR as f64);
    assert!(worst_share <= 1.0);
}

/// How many logs a piece of a phrase leaves, by the length of the piece and by where in
/// the phrase it is taken: phrases are 24-character cuts of CSIC logs.
#[test]
#[ignore = "piece-selectivity measurement; run in release mode on request"]
fn index_piece_selectivity_measured() {
    let one = alone();
    let Some(logs) = csic("index_piece_selectivity_measured") else {
        return;
    };
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    let scratch = Scratch::new(&one, "piece-selectivity");
    let paths = scratch.paths();
    let mut store =
        Store::create(&paths, "csic", VectorOrigin::without_release(&identity(8))).unwrap();
    store
        .add_with(
            &rows_of(&logs, "data/csic-2010/csic_database.csv", 8),
            VectorOrigin::without_release(&identity(8)),
            &mut roomy_budget(),
        )
        .unwrap();
    drop(store);
    drop(logs);
    let path = paths.store_path("csic");
    let connection = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let count = |piece: &str| -> (i64, f64) {
        let started = Instant::now();
        let rows = connection
            .query_row(
                "SELECT count(*) FROM logs_fts WHERE logs_fts MATCH ?1",
                [format!("\"{}\"", piece.replace('"', "\"\""))],
                |row| row.get::<_, i64>(0),
            )
            .unwrap();
        (rows, started.elapsed().as_secs_f64() * 1e3)
    };
    // 200 phrases: 24 characters from a fixed place of every 128th log that is ASCII and
    // long enough; a third each from the start, the middle and the end of the log.
    let mut phrases: Vec<&str> = Vec::new();
    for (index, text) in texts.iter().enumerate().step_by(128) {
        if !text.is_ascii() || text.len() < 80 {
            continue;
        }
        let start = match index / 128 % 3 {
            0 => 0,
            1 => (text.len() - 24) / 2,
            _ => text.len() - 24,
        };
        phrases.push(&text[start..start + 24]);
    }
    println!(
        "{} phrases of 24 characters; logs that hold the whole phrase and logs that a piece leaves (median, mean, most), with the mean time of the index",
        phrases.len()
    );
    let whole: Vec<i64> = phrases
        .iter()
        .map(|phrase| texts.iter().filter(|text| text.contains(*phrase)).count() as i64)
        .collect();
    let summary = |name: &str, counts: &mut Vec<i64>, ms: f64| {
        counts.sort_unstable();
        println!(
            "  {name:28}: median {:6}, mean {:8.0}, most {:6}; {ms:.2} ms",
            counts[counts.len() / 2],
            counts.iter().sum::<i64>() as f64 / counts.len() as f64,
            counts[counts.len() - 1],
        );
    };
    summary("the whole phrase", &mut whole.clone(), 0.0);
    // Two and three pieces at once: the ends, and the ends with the middle.
    let count_all = |pieces: &[&str]| -> (i64, f64) {
        let started = Instant::now();
        let query = pieces
            .iter()
            .map(|piece| format!("\"{}\"", piece.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(" AND ");
        let rows = connection
            .query_row(
                "SELECT count(*) FROM logs_fts WHERE logs_fts MATCH ?1",
                [query],
                |row| row.get::<_, i64>(0),
            )
            .unwrap();
        (rows, started.elapsed().as_secs_f64() * 1e3)
    };
    for chars in [3usize, 4, 6, 8] {
        for middle in [false, true] {
            let mut counts = Vec::new();
            let mut ms = 0.0;
            for phrase in &phrases {
                let mut pieces = vec![&phrase[..chars], &phrase[phrase.len() - chars..]];
                if middle {
                    let start = (phrase.len() - chars) / 2;
                    pieces.push(&phrase[start..start + chars]);
                }
                let (rows, took) = count_all(&pieces);
                counts.push(rows);
                ms += took;
            }
            let name = if middle {
                format!("first, middle, last {chars}")
            } else {
                format!("first and last {chars}")
            };
            summary(&name, &mut counts, ms / phrases.len() as f64);
        }
    }
    for chars in [3usize, 4, 6, 8, 12, 16, 24] {
        for (place, pick) in [("first", 0usize), ("last", 1), ("middle", 2)] {
            let mut counts = Vec::new();
            let mut ms = 0.0;
            for phrase in &phrases {
                let start = match pick {
                    0 => 0,
                    1 => phrase.len() - chars,
                    _ => (phrase.len() - chars) / 2,
                };
                let (rows, took) = count(&phrase[start..start + chars]);
                counts.push(rows);
                ms += took;
            }
            let ms = ms / phrases.len() as f64;
            summary(&format!("{place} {chars} characters"), &mut counts, ms);
        }
    }
}
