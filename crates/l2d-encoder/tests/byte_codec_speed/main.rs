//! `ByteCodec` (task 2.5): no allocation per text or per batch, and its throughput.
//!
//! This binary counts the heap allocations of the calling thread, so the claim "encoding
//! allocates nothing once the batch buffer exists" is a test and not a reading of the
//! code.
//!
//! The throughput measurement runs on request, in release, on the 25,608 distinct texts
//! of HTTP CSIC 2010 (`data/csic-2010/csic_database.csv` of the project, or the file
//! `L2D_CSIC_CSV` names):
//!
//! ```text
//! $env:L2D_CSIC_CSV = "D:\Source\log2decision\data\csic-2010\csic_database.csv"
//! cargo test --release -p l2d-encoder --test byte_codec_speed -- --ignored --nocapture --test-threads=1
//! ```
//!
//! It prints logs per second on one thread for text to flags alone and for text to the
//! float batch `[32, 64, 1, 256]` (bytes plus table lookup), in both input modes, next
//! to the 30,000 logs per second the NPU ran the spike model at (task 2.2).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::Instant;

use l2d_core::{Csic2010Adapter, ProjectPaths};
#[path = "../npu_support/resources.rs"]
mod resources;
use l2d_encoder::{ByteCodec, ByteTable, InputArch, InputMode};

mod allocation;
mod throughput;

// Both default tests stay in `allocation`, preserving their relative libtest order.

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: every call is passed on to the system allocator unchanged; the counter is a
// thread-local cell without a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Allocations and reallocations of this thread so far.
fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

fn codec(mode: InputMode) -> ByteCodec {
    let table = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/science-2.1.table.bin");
    let table = ByteTable::read(&table, &InputArch::V1).unwrap();
    ByteCodec::new(InputArch::V1, table, mode).unwrap()
}

/// What one pass over the texts saw.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
struct Pass {
    texts: u64,
    batches: u64,
    last_rows: usize,
    truncated: u64,
    empty: u64,
    read_bytes: u64,
    /// A sum over the values' bits of one position per row, so the batch is used.
    check: u64,
}

/// Encodes all texts batch after batch into the one buffer, as a session will.
fn encode_all(codec: &ByteCodec, batch: &mut l2d_encoder::InputBatch, texts: &[String]) -> Pass {
    let mut pass = Pass::default();
    let mut texts = texts.iter().map(String::as_str);
    let row = codec.arch().row_values();
    loop {
        let rows = codec.fill(batch, &mut texts);
        if rows == 0 {
            break;
        }
        pass.batches += 1;
        pass.last_rows = rows;
        pass.texts += rows as u64;
        for flags in batch.texts() {
            pass.truncated += u64::from(flags.truncated);
            pass.empty += u64::from(flags.empty);
            pass.read_bytes += flags.read_bytes as u64;
        }
        // The buffer a session would lend to the runtime here.
        let values = std::hint::black_box(batch.values());
        for at in 0..rows {
            pass.check = pass
                .check
                .wrapping_add(u64::from(values[at * row].to_bits()));
        }
    }
    pass
}

/// The session's image buffer (task 2.6) with the row writer task 2.12 measured with:
/// one pass over the texts in images of `rows`, the values compared bit for bit when
/// `compare` is set. Returns (texts, images, a sum over the values so that they are used).
fn images_of(
    codec: &ByteCodec,
    buffer: &mut l2d_encoder::encode::RowImage,
    texts: &[&str],
    compare: Option<(&mut l2d_encoder::encode::ImageInput<f32>, &mut [f32])>,
) -> (u64, u64, u64) {
    let rows = buffer.rows();
    let (mut count, mut images, mut check) = (0u64, 0u64, 0u64);
    let mut compare = compare;
    let mut written = 0usize;
    for image in texts.chunks(rows) {
        let flags = buffer.fill(image);
        count += flags.len() as u64;
        images += 1;
        let values = std::hint::black_box(buffer.values());
        check = check.wrapping_add(u64::from(values[values.len() / 2].to_bits()));
        if let Some((writer, expected)) = &mut compare {
            for (row, text) in image.iter().enumerate() {
                let described = writer.write(codec, text, rows, row, expected);
                assert_eq!(described, buffer.flags()[row]);
            }
            for row in image.len()..written {
                writer.clear_row(rows, row, expected);
            }
            written = image.len();
            assert!(
                values
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "image {images} differs from the row writer's"
            );
        }
    }
    (count, images, check)
}
