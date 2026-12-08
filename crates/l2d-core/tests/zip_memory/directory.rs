//! The directory: one of 30,000 entries is held as counted, and archives changed at
//! random, mostly in the directory and end records, are read or refused within the
//! memory limit.

use super::*;

/// The directory of an archive of 30,000 entries in memory: what opening takes here,
/// and what the `zip` crate's reader takes for the same directory. The tool does not
/// use the crate's reader (task notes, 1.16); this is the measured part of the reason.
#[test]
fn the_directory_of_many_entries_is_held_as_counted() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("directory");
    let many = scratch.archive("many-entries.zip", |writer| {
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for index in 0..30_000u32 {
            writer
                .start_file(format!("host-{}/logs/e{index}.log", index % 40), options)
                .unwrap();
            writer.write_all(b"one line\n").unwrap();
        }
    });
    let budget = MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    let before = CURRENT.load(Ordering::Relaxed);
    let (input, peak) =
        measure(|| ZipInput::open(&many, &ZipInputSettings::default(), &budget).unwrap());
    let kept = CURRENT.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let counted = input.held_bytes();
    drop(input);

    let before = CURRENT.load(Ordering::Relaxed);
    let (reference, crate_peak) = measure(|| {
        let file = std::io::BufReader::new(std::fs::File::open(&many).unwrap());
        zip::ZipArchive::new(file).unwrap()
    });
    let crate_kept = CURRENT.load(Ordering::Relaxed).saturating_sub(before) as u64;
    assert_eq!(reference.len(), 30_000);
    drop(reference);

    eprintln!(
        "directory of 30,000 entries: this reader keeps {:.2} MiB (peak {:.2} MiB while it \
         opens, hash buffer included) and counts {:.2} MiB; the zip crate's reader keeps {:.2} \
         MiB (peak {:.2} MiB)",
        kept as f64 / MIB as f64,
        peak as f64 / MIB as f64,
        counted as f64 / MIB as f64,
        crate_kept as f64 / MIB as f64,
        crate_peak as f64 / MIB as f64,
    );
    assert!(
        kept <= counted && peak <= counted,
        "the opened archive keeps {kept} bytes (peak {peak}) and counts {counted}"
    );
}

/// A small generator of numbers that is the same on every run (xorshift64).
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

/// Archives with bytes changed at random, most of them in the directory and the end
/// records: whatever the directory then claims, opening and reading neither panics nor
/// takes more memory than the limit leaves. The changes are the same on every run.
#[test]
fn mutated_archives_are_read_or_refused_within_the_memory_limit() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("mutated");
    let good = scratch.archive("good.zip", |writer| {
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let deflated = zip::write::SimpleFileOptions::default();
        writer.add_directory("logs/", stored).unwrap();
        writer.start_file("logs/a.log", stored).unwrap();
        writer.write_all(b"one\ntwo\n\nthree\n").unwrap();
        writer.start_file("logs/b.log", deflated).unwrap();
        writer
            .write_all("a line that repeats\n".repeat(300).as_bytes())
            .unwrap();
        writer
            .start_file("logs/large.log", deflated.large_file(true))
            .unwrap();
        writer.write_all(b"behind zip64 fields\n").unwrap();
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(b"inside gzip\n").unwrap();
        writer.start_file("logs/c.log.gz", stored).unwrap();
        writer.write_all(&encoder.finish().unwrap()).unwrap();
    });
    let good = std::fs::read(&good).unwrap();
    let directory_at = good
        .windows(4)
        .position(|window| window == b"PK\x01\x02")
        .unwrap();
    let defaults = ZipInputSettings::default();
    let usable = 16 * MIB;
    let memory = MemorySettings {
        memory_limit_bytes: Some(BASELINE + usable),
        ..MemorySettings::default()
    };

    // Warm up: the first read starts the thread pool, which is not the read's memory.
    let path = scratch.dir.join("mutated.zip");
    std::fs::write(&path, &good).unwrap();
    let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
    let (whole, _, _) = read_all(&path, &defaults, &mut budget).unwrap();
    assert_eq!(whole.input.records, 306);

    let mut random = Seeded(0x9e37_79b9_7f4a_7c15);
    let (mut completed, mut refused, mut invalid, mut damaged, mut largest) = (0, 0, 0, 0, 0u64);
    for round in 0..1_500 {
        let mut bytes = good.clone();
        for _ in 0..1 + random.below(4) {
            // Three of four changes fall into the directory and the end records.
            let tail = bytes.len().saturating_sub(directory_at);
            let at = if tail == 0 || random.below(4) == 0 {
                random.below(bytes.len())
            } else {
                directory_at + random.below(tail)
            };
            match random.below(5) {
                // A field of all ones is how zip64 announces itself.
                0 => {
                    let end = (at + 4).min(bytes.len());
                    bytes[at..end].fill(0xff);
                }
                1 => bytes[at] = 0,
                2 => bytes[at] ^= 1 << random.below(8),
                3 => bytes[at] = random.next() as u8,
                // Cut off, rarely: most archives should still have an end record.
                _ if random.below(8) == 0 => bytes.truncate(at.max(1)),
                _ => bytes[at] = bytes[at].wrapping_add(1),
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
        let (result, growth) = measure(|| read_all(&path, &defaults, &mut budget));
        largest = largest.max(growth);
        assert!(
            growth <= usable,
            "round {round}: the heap grew by {growth} bytes under a limit that leaves {usable}"
        );
        match result {
            Ok((summary, _, _)) => {
                assert_eq!(
                    summary
                        .entries
                        .iter()
                        .map(|entry| entry.records)
                        .sum::<u64>(),
                    summary.input.records,
                    "round {round}"
                );
                completed += 1;
                damaged += u64::from(summary.damaged().count() > 0);
            }
            Err(L2dError::Refused { .. }) => refused += 1,
            Err(L2dError::InvalidInput { .. }) => invalid += 1,
            Err(other) => panic!("round {round}: {other:?}"),
        }
    }
    eprintln!(
        "1,500 mutated archives: {completed} read ({damaged} of them with a damaged entry), \
         {invalid} not an archive or with a damaged directory, {refused} refused; largest heap \
         growth {:.2} MiB under a limit that leaves {} MiB",
        largest as f64 / MIB as f64,
        usable / MIB
    );
    assert!(completed > 100 && invalid > 100 && damaged > 20);
}
