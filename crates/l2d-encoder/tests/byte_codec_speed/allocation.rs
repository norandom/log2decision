//! Allocation counts for preallocated batches and image buffers.
//! Exercises both input modes on the test thread.

use super::*;

#[test]
fn encoding_allocates_nothing_per_text_or_per_batch() {
    // 1,000 texts of 0 to 2,999 bytes, some without payload, some with multi-byte
    // characters: 31 full batches and one of 8.
    let texts: Vec<String> = (0..1_000usize)
        .map(|at| match at % 4 {
            0 => format!("GET /a/{at}?{}", "p=\u{e9}&".repeat(at % 600)),
            1 => format!("POST /b/{at}\n{}", "x".repeat(at * 3)),
            2 => format!("line {at} without a delimiter"),
            _ => String::new(),
        })
        .collect();
    for mode in InputMode::ALL {
        let codec = codec(mode);
        let mut batch = codec.new_batch();
        let before = allocations();
        let first = encode_all(&codec, &mut batch, &texts);
        let second = encode_all(&codec, &mut batch, &texts);
        let allocated = allocations() - before;
        assert_eq!(
            allocated,
            0,
            "{}: allocations while encoding",
            mode.as_str()
        );
        assert_eq!(first, second);
        assert_eq!(
            (first.texts, first.batches, first.last_rows),
            (1_000, 32, 8)
        );
        // The single-text calls allocate nothing either.
        let mut row = vec![0.0f32; InputArch::V1.row_values()];
        let mut ids = [0u8; 256];
        let before = allocations();
        for text in &texts {
            let a = codec.encode_text(text, &mut row);
            let b = codec.byte_ids(text, &mut ids);
            assert!(a == b && a == codec.describe(text));
        }
        assert_eq!(allocations() - before, 0);
    }
    // The counter does count: the buffer itself is two allocations (values and flags).
    let codec = codec(InputMode::Whole);
    let before = allocations();
    let batch = codec.new_batch();
    assert_eq!(allocations() - before, 2);
    drop(batch);
}

#[test]
fn the_image_buffer_of_a_session_allocates_nothing_per_text_or_per_image() {
    use l2d_encoder::encode::{ImageInput, RowImage};
    // 1,000 texts as in the batch test: 15 images of 64 rows and one of 40.
    let texts: Vec<String> = (0..1_000usize)
        .map(|at| match at % 4 {
            0 => format!("GET /a/{at}?{}", "p=\u{e9}&".repeat(at % 600)),
            1 => format!("POST /b/{at}\n{}", "x".repeat(at * 3)),
            2 => format!("line {at} without a delimiter"),
            _ => String::new(),
        })
        .collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
    for mode in InputMode::ALL {
        let codec = codec(mode);
        let before = allocations();
        let mut buffer = RowImage::new(codec.clone(), 64);
        // The buffer: the table (the codec's clone), its copy in channel order (built in
        // a vector, then boxed), the values, the texts' bytes, the lengths, the flags.
        assert_eq!(allocations() - before, 6, "{}", mode.as_str());
        assert_eq!(
            buffer.held_bytes(),
            (64 * 64 * 256 * 4 + 2 * 65_536 + 64 * 256 + 64 * (8 + 32)) as u64
        );

        let before = allocations();
        let first = images_of(&codec, &mut buffer, &texts, None);
        let second = images_of(&codec, &mut buffer, &texts, None);
        assert_eq!(allocations() - before, 0, "{}", mode.as_str());
        assert_eq!(first, second);
        assert_eq!((first.0, first.1), (1_000, 16));

        // And it holds, image after image, what the row writer writes into a buffer of
        // its own: long after short, an image of 40 rows after one of 64, a new pass
        // over a buffer that the last image left partly filled.
        let mut writer = ImageInput::float(&codec);
        let mut expected = vec![0f32; writer.image_values(64)];
        let mut fresh = RowImage::new(codec.clone(), 64);
        for _ in 0..2 {
            let compared = images_of(
                &codec,
                &mut fresh,
                &texts,
                Some((&mut writer, &mut expected[..])),
            );
            assert_eq!(compared, first);
        }
    }
}
