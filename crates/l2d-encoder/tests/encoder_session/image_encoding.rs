//! Image encoding using a model stand-in.
//! Covers row order, flags, buffer reuse and failed runs.

use super::*;

const DIMENSION: usize = 4;
const ROWS: usize = 4;

fn weight(d: usize, c: usize, t: usize) -> f32 {
    ((d * 31 + c * 7 + t * 3) % 11) as f32 - 5.0
}

fn bias(d: usize) -> f32 {
    (d + 1) as f32 * 0.25
}

/// What the stand-in computes for one text's input `[channels][input_bytes]`.
fn formula(input: &[f32], channels: usize, width: usize) -> Vec<f32> {
    (0..DIMENSION)
        .map(|d| {
            let mut value = bias(d);
            for c in 0..channels {
                for t in 0..width {
                    value += input[c * width + t] * weight(d, c, t);
                }
            }
            value
        })
        .collect()
}

/// The images a stand-in was given, one after the other.
type Seen = Rc<RefCell<Vec<Vec<f32>>>>;

/// The stand-in for the model: row `n` of the output is the formula of row `n` of the
/// image. It keeps every image it was given.
#[derive(Default)]
struct StandIn {
    seen: Seen,
    /// Fail the run with this number (from 0).
    fail_at: Option<usize>,
    /// In the run with this number (from 0), every value of this row's output is this.
    spoil: Option<(usize, usize, f32)>,
}

impl ImageModel for StandIn {
    fn run(&mut self, image: &RowImage, output: &mut [f32]) -> Result<(), EncoderError> {
        let run = self.seen.borrow().len();
        self.seen.borrow_mut().push(image.values().to_vec());
        if self.fail_at == Some(run) {
            return Err(EncoderError::Failed {
                detail: format!("run {run} failed"),
            });
        }
        let [one, channels, rows, width] = image.dims().map(|dim| dim as usize);
        assert_eq!(one, 1);
        assert_eq!(output.len(), DIMENSION * rows);
        let values = image.values();
        let mut input = vec![0f32; channels * width];
        for n in 0..rows {
            for c in 0..channels {
                let at = c * rows * width + n * width;
                input[c * width..(c + 1) * width].copy_from_slice(&values[at..at + width]);
            }
            for (d, value) in formula(&input, channels, width).into_iter().enumerate() {
                output[d * rows + n] = value;
            }
        }
        if let Some((at, row, value)) = self.spoil
            && at == run
        {
            for d in 0..DIMENSION {
                output[d * rows + row] = value;
            }
        }
        Ok(())
    }
}

fn tiny_codec(mode: InputMode) -> ByteCodec {
    let arch = tiny_arch().input;
    let table = ByteTable::from_le_bytes(&table_bytes(arch.channels), &arch).unwrap();
    ByteCodec::new(arch, table, mode).unwrap()
}

fn encoder(mode: InputMode) -> (ImageEncoder<StandIn>, Seen) {
    let model = StandIn::default();
    let seen = model.seen.clone();
    (
        ImageEncoder::new(tiny_codec(mode), DIMENSION, ROWS, model),
        seen,
    )
}

/// The vector of a text by the codec's own row layout and the formula: no image.
fn alone(codec: &ByteCodec, text: &str) -> (Vec<f32>, TextInput) {
    let arch = codec.arch();
    let mut input = vec![0f32; arch.row_values()];
    let flags = codec.encode_text(text, &mut input);
    let mut vector = formula(&input, arch.channels as usize, arch.input_bytes as usize);
    l2_normalize(&mut vector);
    (vector, flags)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Eleven texts for images of four rows: two full images and one of three. Lengths
/// around the input length of 8 bytes, a NUL byte, an empty text, a text without payload.
const TEXTS: [&str; 11] = [
    "GET /a?x=1",
    "POST /b\nuser=admin",
    "",
    "GET /c?0123456789abcdef",
    "no payload at all here",
    "GET /d?12345678",
    "a?b\0c",
    "GET /e?",
    "x?y",
    "GET /a?x=1&y=2",
    "?zzzzzzzzz",
];

#[test]
fn one_unit_vector_per_text_in_input_order_with_a_last_image_that_is_not_full() {
    for mode in InputMode::ALL {
        let (mut encoder, seen) = encoder(mode);
        let codec = tiny_codec(mode);
        let encoded = encoder.encode(&TEXTS).unwrap();
        assert_eq!(encoded.len(), TEXTS.len());
        assert_eq!(seen.borrow().len(), 3, "11 texts are 3 images of 4 rows");
        for (text, entry) in TEXTS.iter().zip(&encoded) {
            let (vector, flags) = alone(&codec, text);
            assert_eq!(entry.vector.len(), DIMENSION);
            assert_eq!(bits(&entry.vector), bits(&vector), "{mode:?} {text:?}");
            assert_eq!(entry.input, flags, "{mode:?} {text:?}");
            let length: f64 = entry
                .vector
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!((length - 1.0).abs() < 1e-6, "{text:?} has length {length}");
        }
        let stats = encoder.stats();
        assert_eq!((stats.texts, stats.images), (11, 3));
        assert!(stats.seconds > 0.0 && stats.logs_per_second().unwrap() > 0.0);
        assert!(stats.write_seconds + stats.run_seconds + stats.read_seconds <= stats.seconds);
    }
}

#[test]
fn both_truncation_flags_come_back_with_each_vector() {
    let (mut encoder, _) = encoder(InputMode::Payload);
    let encoded = encoder.encode(&TEXTS).unwrap();
    let flags: Vec<(bool, bool, bool)> = encoded
        .iter()
        .map(|entry| {
            (
                entry.input.truncated,
                entry.input.text_longer_than_input,
                entry.input.empty,
            )
        })
        .collect();
    assert_eq!(
        flags,
        [
            (false, true, false),  // "GET /a?x=1": payload `x=1`, 10 bytes in all
            (true, true, false),   // payload `user=admin`
            (false, false, true),  // the empty text
            (true, true, false),   // a payload of 16 bytes
            (false, true, true),   // no payload: nothing read, yet longer than the input
            (false, true, false),  // a payload of exactly 8 bytes
            (false, false, false), // `b\0c`
            (false, false, true),  // an empty payload
            (false, false, false), // `y`
            (false, true, false),  // payload `x=1&y=2`, 7 bytes
            (true, true, false),   // a payload of 9 bytes
        ]
    );
}

#[test]
fn a_text_gets_the_same_vector_whatever_its_row_and_its_neighbours() {
    let (mut encoder, _) = encoder(InputMode::Whole);
    let probe = "GET /a?x=1";
    let expected = bits(&alone(&tiny_codec(InputMode::Whole), probe).0);
    // Alone, in every row of a full image among changing neighbours, in an image that
    // is not full, and repeated.
    assert_eq!(bits(&encoder.encode(&[probe]).unwrap()[0].vector), expected);
    for row in 0..ROWS {
        for others in [["zzzzzzzzzzzz"; 3], ["", "", ""], ["a", "bb", "ccc"]] {
            let mut texts = others.to_vec();
            texts.insert(row, probe);
            let encoded = encoder.encode(&texts).unwrap();
            assert_eq!(
                bits(&encoded[row].vector),
                expected,
                "row {row}, {others:?}"
            );
        }
    }
    for count in 1..=ROWS * 2 + 1 {
        let encoded = encoder.encode(&vec![probe; count]).unwrap();
        assert!(
            encoded.iter().all(|entry| bits(&entry.vector) == expected),
            "{count} times"
        );
    }
}

#[test]
fn the_rows_after_the_last_text_are_empty_inputs() {
    let (mut encoder, seen) = encoder(InputMode::Whole);
    let arch = tiny_arch().input;
    let (channels, width) = (arch.channels as usize, arch.input_bytes as usize);
    encoder.encode(&["aaaaaaaaaaaa"; ROWS]).unwrap();
    encoder.encode(&["b"]).unwrap();
    encoder.encode(&["cc", "dd", "ee"]).unwrap();
    encoder.encode(&["f", "g"]).unwrap();
    let seen = seen.borrow();
    let used = [4usize, 1, 3, 2];
    assert_eq!(seen.len(), used.len());
    for (image, used) in seen.iter().zip(used) {
        for c in 0..channels {
            for row in 0..ROWS {
                let line = &image[c * ROWS * width + row * width..][..width];
                assert_eq!(
                    line.iter().all(|value| value.to_bits() == 0),
                    row >= used,
                    "channel {c}, row {row} of an image of {used} texts"
                );
            }
        }
    }
}

#[test]
fn vectors_and_flags_are_appended_to_the_callers_buffers() {
    let (mut encoder, _) = encoder(InputMode::Whole);
    let codec = tiny_codec(InputMode::Whole);
    let mut vectors = vec![7.0f32; 3];
    let mut flags = vec![TextInput::default()];
    encoder
        .encode_into(&TEXTS[..6], &mut vectors, &mut flags)
        .unwrap();
    encoder
        .encode_into(&TEXTS[6..], &mut vectors, &mut flags)
        .unwrap();
    assert_eq!(vectors.len(), 3 + TEXTS.len() * DIMENSION);
    assert_eq!(flags.len(), 1 + TEXTS.len());
    assert_eq!(vectors[..3], [7.0; 3]);
    for (index, text) in TEXTS.iter().enumerate() {
        let (vector, input) = alone(&codec, text);
        let at = 3 + index * DIMENSION;
        assert_eq!(
            bits(&vectors[at..at + DIMENSION]),
            bits(&vector),
            "{text:?}"
        );
        assert_eq!(flags[1 + index], input);
    }
    // The same vectors as `encode`.
    let encoded = encoder.encode(&TEXTS).unwrap();
    let flat: Vec<f32> = encoded
        .iter()
        .flat_map(|entry| entry.vector.clone())
        .collect();
    assert_eq!(bits(&flat), bits(&vectors[3..]));
}

#[test]
fn no_text_is_no_run() {
    let (mut encoder, seen) = encoder(InputMode::Whole);
    assert_eq!(encoder.encode(&[]).unwrap(), Vec::new());
    assert!(seen.borrow().is_empty());
    assert_eq!(encoder.stats().logs_per_second(), None);
    assert_eq!((encoder.stats().texts, encoder.stats().images), (0, 0));
}

#[test]
fn a_failed_run_is_an_error_and_leaves_the_callers_buffers_as_they_were() {
    let model = StandIn {
        fail_at: Some(1),
        ..StandIn::default()
    };
    let mut encoder = ImageEncoder::new(tiny_codec(InputMode::Whole), DIMENSION, ROWS, model);
    let error = encoder.encode(&TEXTS).unwrap_err();
    assert_eq!(
        error,
        EncoderError::Failed {
            detail: "run 1 failed".into()
        }
    );
    // Only the texts of the image that ran are counted.
    assert_eq!((encoder.stats().texts, encoder.stats().images), (4, 1));

    let model = StandIn {
        fail_at: Some(2),
        ..StandIn::default()
    };
    let mut encoder = ImageEncoder::new(tiny_codec(InputMode::Whole), DIMENSION, ROWS, model);
    let mut vectors = vec![1.0f32, 2.0];
    let mut flags = Vec::new();
    assert!(
        encoder
            .encode_into(&TEXTS, &mut vectors, &mut flags)
            .is_err()
    );
    assert_eq!(vectors, [1.0, 2.0]);
    assert!(flags.is_empty());
}

#[test]
fn a_model_output_that_is_zero_or_not_finite_is_an_error_and_no_vector() {
    for (value, expected) in [
        (0.0f32, "length 0"),
        (f32::NAN, "length NaN"),
        (f32::INFINITY, "length inf"),
    ] {
        // The second image (texts 4 to 7), its row 2: text 6.
        let model = StandIn {
            spoil: Some((1, 2, value)),
            ..StandIn::default()
        };
        let mut encoder = ImageEncoder::new(tiny_codec(InputMode::Whole), DIMENSION, ROWS, model);
        let mut vectors = vec![1.0f32, 2.0];
        let mut flags = Vec::new();
        let error = encoder
            .encode_into(&TEXTS, &mut vectors, &mut flags)
            .unwrap_err();
        let EncoderError::Failed { detail } = &error else {
            panic!("{error}");
        };
        assert!(
            detail.contains("text 6") && detail.contains(expected),
            "{value}: {detail}"
        );
        // The callers' buffers are as they were, and only the first image is counted.
        assert_eq!(vectors, [1.0, 2.0]);
        assert!(flags.is_empty());
        assert_eq!((encoder.stats().texts, encoder.stats().images), (4, 1));
    }
    // A spoiled row after the last text of an image that is not full is not a text's
    // vector and is not looked at: the third image holds three texts.
    let model = StandIn {
        spoil: Some((2, 3, f32::NAN)),
        ..StandIn::default()
    };
    let mut encoder = ImageEncoder::new(tiny_codec(InputMode::Whole), DIMENSION, ROWS, model);
    assert_eq!(encoder.encode(&TEXTS).unwrap().len(), TEXTS.len());
}

#[test]
fn the_buffers_of_a_session_are_fixed_and_stated() {
    // Architecture v1 at the session's 64 rows, dimension 128.
    let parts = Parts::spike();
    let arch = EncoderArch::V1;
    let table = ByteTable::from_le_bytes(&parts.table, &arch.input).unwrap();
    let codec = ByteCodec::new(arch.input, table, InputMode::Payload).unwrap();
    let rows = ROWS_PER_IMAGE as usize;
    assert_eq!(rows, 64);
    let encoder = ImageEncoder::new(codec, 128, rows, StandIn::default());
    let image = 64 * 64 * 256 * 4; // the image: channels x rows x input bytes floats
    let tables = 2 * 256 * 64 * 4; // the codec's table and its copy in channel order
    let texts = 64 * 256; // the bytes of one image's texts
    let per_row = 64 * (std::mem::size_of::<usize>() + std::mem::size_of::<TextInput>());
    let output = 128 * 64 * 4; // the model's output of one image
    let vectors = 64 * 128 * 4; // one image's vectors
    assert_eq!(
        encoder.held_bytes(),
        (image + tables + texts + per_row + output + vectors) as u64
    );
    assert_eq!(encoder.held_bytes(), 4_409_856);
    assert_eq!((encoder.rows(), encoder.dimension()), (64, 128));
}
