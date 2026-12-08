//! Helpers that several children use and `main.rs` has no room for (it imports them
//! with `use shared::*;`, hence `pub(super)`): long texts of a kind, the CSIC logs, the
//! text index check, and from section Searching (banner in `searching`) budgets, query
//! vectors, search bounds and phrase filters; `repository` and `next` serve these only.

use super::*;

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

pub(super) fn assert_fts_consistent(path: &Path) {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .unwrap()
        .execute(
            "INSERT INTO logs_fts(logs_fts, rank) VALUES ('integrity-check', 1)",
            [],
        )
        .expect("the FTS5 index agrees with the logs table");
}

/// The next number of a fixed pseudo-random sequence.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// What a long text is made of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Kind {
    /// Request lines from a small vocabulary, as a log has them: few distinct trigrams.
    Realistic,
    /// Random printable ASCII, 90 symbols: at most 729,000 distinct trigrams.
    Noisy,
    /// Random two-byte characters (U+0100 to U+07FF): nearly every trigram is new, and
    /// there is one for every two bytes.
    Distinct,
    /// The worst case for the text index: ASCII, one trigram per byte, and no trigram
    /// repeats for as long as there are new ones (101 symbols that differ after case
    /// folding: 1,030,301 trigrams). The text counts upwards in base 101, three symbols
    /// to a number.
    Counting,
}

pub(super) fn long_text(kind: Kind, bytes: usize, seed: u64) -> String {
    const WORDS: [&str; 12] = [
        "id",
        "nombre",
        "precio",
        "cantidad",
        "login",
        "pwd",
        "modo",
        "entrar",
        "Vino+Rioja",
        "Jamon+Iberico",
        "B1=Anadir+al+carrito",
        "remember=on",
    ];
    let mut state = seed | 1;
    let mut text = String::with_capacity(bytes + 128);
    while text.len() < bytes {
        match kind {
            Kind::Realistic => {
                let n = next(&mut state);
                text.push_str(&format!(
                    "GET http://localhost:8080/tienda1/publico/anadir.jsp?{}={}&{}={}&{}\n",
                    WORDS[(n % 12) as usize],
                    n % 100_000,
                    WORDS[((n >> 8) % 12) as usize],
                    WORDS[((n >> 16) % 12) as usize],
                    WORDS[((n >> 24) % 12) as usize],
                ));
            }
            Kind::Noisy => text.push(char::from(b'!' + (next(&mut state) % 90) as u8)),
            Kind::Distinct => text.push(
                char::from_u32(0x100 + (next(&mut state) % 0x700) as u32)
                    .expect("the range holds characters only"),
            ),
            Kind::Counting => {
                // The bytes 1 to 127 without the capital letters, which fold to the small
                // ones.
                let symbol = |digit: usize| {
                    let byte = 1 + digit as u8;
                    char::from(if byte >= b'A' { byte + 26 } else { byte })
                };
                let number = text.len() / 3 + seed as usize;
                text.push(symbol(number / (101 * 101) % 101));
                text.push(symbol(number / 101 % 101));
                text.push(symbol(number % 101));
            }
        }
    }
    while text.len() > bytes {
        text.pop();
    }
    text
}

/// 200 short logs and then `long` texts of `bytes` bytes of `kind`, with 8-dimension
/// vectors.
pub(super) fn rows_with_long_texts(kind: Kind, bytes: usize, long: usize) -> DataFrame {
    let mut records: Vec<LogRecord> = (0..200u64)
        .map(|index| LogRecord {
            text: format!(
                "GET /short/{index}?x={}",
                long_text(Kind::Noisy, 60, index + 7)
            ),
            label: Label::Good,
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    for index in 0..long as u64 {
        records.push(LogRecord {
            text: long_text(kind, bytes, 1_000 + index),
            label: Label::Bad,
            group: None,
            first_position: 201 + index,
            occurrences: 1,
        });
    }
    let logs = LogsFrame::from_records(&records).unwrap();
    drop(records);
    rows_of(&logs, "long", 8)
}

/// 300 short logs from `source`, with 8-dimension vectors.
pub(super) fn short_rows(source: &str) -> DataFrame {
    let records: Vec<LogRecord> = (0..300u64)
        .map(|index| LogRecord {
            text: format!(
                "GET /later/{index}?x={}",
                long_text(Kind::Noisy, 60, index + 11)
            ),
            label: Label::Good,
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    rows_of(&LogsFrame::from_records(&records).unwrap(), source, 8)
}

/// The CSIC logs frame, or `None` with a note when the dataset is absent.
pub(super) fn csic(test: &str) -> Option<LogsFrame> {
    let path = match Csic2010Adapter::locate(&ProjectPaths::new(repository()), None) {
        Ok(path) => path,
        Err(error @ L2dError::Missing { .. }) => {
            eprintln!("SKIPPED {test}: {error}");
            return None;
        }
        Err(other) => panic!("locating the dataset failed: {other:?}"),
    };
    let (logs, _) = Csic2010Adapter::new()
        .read(&path)
        .expect("the dataset is readable");
    Some(logs)
}

/// A budget that does not depend on the host, with a limit or a batch size if given.
pub(super) fn fixed_budget(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(64 << 30)).expect("the budget is usable")
}

/// `count` query vectors of `dimension`, one after the other.
pub(super) fn query_vectors(count: u64, dimension: u16) -> Vec<f32> {
    let records: Vec<LogRecord> = (0..count)
        .map(|index| LogRecord {
            text: format!("a log that is searched for, number {index}"),
            label: Label::Unknown,
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    vectors_of(&LogsFrame::from_records(&records).unwrap(), dimension)
}

/// Asserts that a nearest search stayed within what it asked: SQLite within the share
/// of a search with its filter, the Rust side within the rest (and its part of what
/// is held for reading texts, the lower-case copy).
pub(super) fn assert_nearest_within(
    what: &str,
    store: &Store,
    filter: &Filter,
    found: &Nearest,
    stored: u64,
    taken: &Taken,
) {
    let asked = asked_by(found, stored);
    let explained = store.explain(filter).unwrap();
    let sqlite_share = explained.held_bytes;
    let text_share = TEXT_READ_FACTOR * explained.longest_text_bytes;
    assert!(sqlite_share >= SEARCH_FIXED_BYTES && sqlite_share <= found.held_bytes);
    let plan = found.plan.as_ref().expect("the search read the store");
    println!(
        "{what}: {} hits of {} candidates; SQLite heap peak {:.2} MiB of {:.2} MiB held for \
         it, Rust heap peak {:.3} MiB, together {:.2} of the {:.2} MiB asked of the budget \
         ({} bytes per row, batches of up to {} rows)",
        found.hits.height(),
        found.candidates,
        taken.sqlite_bytes as f64 / MIB,
        sqlite_share as f64 / MIB,
        taken.rust_bytes as f64 / MIB,
        (taken.sqlite_bytes + taken.rust_bytes) as f64 / MIB,
        asked as f64 / MIB,
        plan.bytes_per_row,
        plan.max_rows_used,
    );
    assert!(
        taken.sqlite_bytes > 0,
        "SQLite's allocation counters are off"
    );
    assert!(
        taken.sqlite_bytes <= sqlite_share,
        "{what}: SQLite took {} bytes, {sqlite_share} were held for it",
        taken.sqlite_bytes,
    );
    assert!(
        taken.rust_bytes <= asked - sqlite_share + text_share,
        "{what}: the Rust side took {} bytes of the {} asked beside SQLite's share",
        taken.rust_bytes,
        asked - sqlite_share + text_share
    );
    assert!(taken.sqlite_bytes + taken.rust_bytes <= asked);
}

/// Reads the rows that match and asserts that it stayed within what was asked.
pub(super) fn read_within(
    one: &Alone,
    what: &str,
    store: &Store,
    filter: &Filter,
    limit: Option<usize>,
    budget: &mut MemoryBudget,
) -> DataFrame {
    let matching = store
        .matching_with(filter, limit.unwrap_or(usize::MAX), budget)
        .expect("the matching rows are counted");
    let (frame, taken) = measure(one, || match limit {
        Some(limit) => store.text_search_with(filter, limit, budget),
        None => store.vectors_with(
            VectorOrigin::without_release(store.identity()),
            filter,
            budget,
        ),
    });
    let frame = frame.expect("the rows are read");
    let explained = store.explain(filter).unwrap();
    let sqlite_share = explained.held_bytes;
    let text_share = TEXT_READ_FACTOR * explained.longest_text_bytes;
    println!(
        "{what}: {} rows; SQLite heap peak {:.2} MiB of the {:.2} MiB held for it, Rust heap \
         peak {:.3} MiB of the {:.3} MiB asked for the rows; the frame takes {:.3} MiB",
        frame.height(),
        taken.sqlite_bytes as f64 / MIB,
        sqlite_share as f64 / MIB,
        taken.rust_bytes as f64 / MIB,
        matching.read_bytes as f64 / MIB,
        frame.estimated_size() as f64 / MIB,
    );
    assert_eq!(frame.height() as u64, matching.rows);
    assert!(
        taken.sqlite_bytes <= sqlite_share,
        "{what}: SQLite took {} bytes, {sqlite_share} were held for it",
        taken.sqlite_bytes
    );
    assert!(
        taken.rust_bytes <= matching.read_bytes + text_share,
        "{what}: the Rust side took {} bytes, {} were asked",
        taken.rust_bytes,
        matching.read_bytes + text_share
    );
    assert!(taken.sqlite_bytes + taken.rust_bytes <= sqlite_share + matching.read_bytes);
    frame
}

/// A store named `name` with 200 short logs and the one long `text`, 8-dimension
/// vectors.
pub(super) fn store_with_long_text(scratch: &Scratch, name: &str, text: &str) -> Store {
    let mut records: Vec<LogRecord> = (0..200u64)
        .map(|index| LogRecord {
            text: format!(
                "GET /short/{index}?x={}",
                long_text(Kind::Noisy, 60, index + 7)
            ),
            label: Label::Good,
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    records.push(LogRecord {
        text: text.to_string(),
        label: Label::Bad,
        group: None,
        first_position: 201,
        occurrences: 1,
    });
    let mut store = Store::create(
        &scratch.paths(),
        name,
        VectorOrigin::without_release(&identity(8)),
    )
    .unwrap();
    store
        .add_with(
            &rows_of(&LogsFrame::from_records(&records).unwrap(), "long", 8),
            VectorOrigin::without_release(&identity(8)),
            &mut roomy_budget(),
        )
        .expect("the long text is added");
    store
}

/// The phrase searches of the memory tests over one long text: one phrase of 3, 4, 16
/// and 300 characters, four phrases and six, each ignoring case (given in upper case)
/// and case-exactly, and the long text itself as the exact text.
pub(super) fn phrase_filters(text: &str) -> Vec<(String, Filter)> {
    let start = |characters: usize| -> String { text.chars().take(characters).collect() };
    let sets: Vec<(&str, Vec<String>)> = vec![
        ("one phrase of 3 characters", vec![start(3)]),
        ("one phrase of 4 characters", vec![start(4)]),
        ("one phrase of 16 characters", vec![start(16)]),
        ("one phrase of 300 characters", vec![start(300)]),
        ("four phrases", vec![start(5), start(6), start(7), start(8)]),
        (
            "six phrases",
            vec![start(4), start(5), start(6), start(7), start(8), start(9)],
        ),
    ];
    let mut filters = Vec::new();
    for (name, phrases) in sets {
        filters.push((
            format!("{name}, ignoring case"),
            Filter {
                contains: phrases.iter().map(|phrase| phrase.to_uppercase()).collect(),
                ..Filter::default()
            },
        ));
        filters.push((
            format!("{name}, case-exact"),
            Filter {
                contains: phrases,
                case_exact: true,
                ..Filter::default()
            },
        ));
    }
    filters.push((
        "the exact text".to_string(),
        Filter {
            equals: Some(text.to_string()),
            ..Filter::default()
        },
    ));
    filters
}
