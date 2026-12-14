//! On-request CSIC measurements for the image writers and model input.
//! Both measurements use one test thread.

use super::*;

#[test]
#[ignore = "on request, in release: the image writers on the CSIC texts"]
fn csic_throughput_of_the_image_writers_on_one_thread() {
    let _resources = resources::Measurement::start("image writer throughput", false);
    use l2d_encoder::encode::{ImageInput, RowImage};
    const PASSES: usize = 15;
    const ROWS: usize = 64;
    let logs = resources::csic(&csic_path());
    resources::copied_logs(&logs);
    resources::reserve(
        4 * ROWS as u64 * 64 * 256 * 4 + 4 * 1024 * 1024,
        "image writers and codec buffers",
    );
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let n = refs.len();
    println!(
        "byte_codec_speed: image writers, {n} distinct texts, images of {ROWS} rows \
         ([1, 64, {ROWS}, 256] float32, 4 MiB), {PASSES} passes each, alternating; {} build",
        if cfg!(debug_assertions) {
            "DEBUG (figures mean nothing)"
        } else {
            "release"
        }
    );
    for mode in InputMode::ALL {
        let codec = codec(mode);
        let mut batch = codec.new_batch();
        let mut writer = ImageInput::float(&codec);
        let mut by_rows = vec![0f32; writer.image_values(ROWS)];
        let mut buffer = RowImage::new(codec.clone(), ROWS);
        // The two image writers agree on every image.
        let mut expected = vec![0f32; writer.image_values(ROWS)];
        let mut probe = RowImage::new(codec.clone(), ROWS);
        let compared = images_of(
            &codec,
            &mut probe,
            &refs,
            Some((&mut writer, &mut expected[..])),
        );
        assert_eq!(compared.0 as usize, n);

        let (mut batch_s, mut rows_s, mut buffer_s) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..PASSES {
            let started = Instant::now();
            std::hint::black_box(encode_all(&codec, &mut batch, &texts));
            batch_s.push(started.elapsed().as_secs_f64());

            // The writer of task 2.12, as `HeightEncoder` used it.
            let started = Instant::now();
            let mut written = 0usize;
            for image in refs.chunks(ROWS) {
                for (row, text) in image.iter().enumerate() {
                    writer.write(&codec, text, ROWS, row, &mut by_rows);
                }
                for row in image.len()..written {
                    writer.clear_row(ROWS, row, &mut by_rows);
                }
                written = image.len();
                std::hint::black_box(&by_rows);
            }
            rows_s.push(started.elapsed().as_secs_f64());

            let started = Instant::now();
            let pass = images_of(&codec, &mut buffer, &refs, None);
            buffer_s.push(started.elapsed().as_secs_f64());
            assert_eq!(pass, compared);
        }
        let us = |seconds: &mut [f64]| {
            let (median, best) = rate(n, seconds);
            (1e6 / median, 1e6 / best)
        };
        let (batch_median, batch_best) = us(&mut batch_s);
        let (rows_median, rows_best) = us(&mut rows_s);
        let (buffer_median, buffer_best) = us(&mut buffer_s);
        println!(
            "byte_codec_speed: mode {}: us per log, median (best): batch layout of the codec \
             {batch_median:.2} ({batch_best:.2}); image, text by text (task 2.12) \
             {rows_median:.2} ({rows_best:.2}); image, channel by channel into the session's \
             buffer (task 2.6) {buffer_median:.2} ({buffer_best:.2}): {:.2} times the task \
             2.12 writer's speed",
            mode.as_str(),
            rows_median / buffer_median
        );
    }
}

fn csic_path() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let supplied = std::env::var_os("L2D_CSIC_CSV").map(PathBuf::from);
    Csic2010Adapter::locate(&ProjectPaths::new(root), supplied.as_deref())
        .unwrap_or_else(|error| panic!("{error} (set L2D_CSIC_CSV to csic_database.csv)"))
}

/// Logs per second of the passes: (median, best).
fn rate(texts: usize, seconds: &mut [f64]) -> (f64, f64) {
    seconds.sort_by(f64::total_cmp);
    let per = |s: f64| texts as f64 / s;
    (per(seconds[seconds.len() / 2]), per(seconds[0]))
}

#[test]
#[ignore = "on request, in release: throughput on the CSIC texts"]
fn csic_throughput_of_text_to_model_input_on_one_thread() {
    let _resources = resources::Measurement::start("byte codec throughput", false);
    const NPU_LOGS_PER_SECOND: f64 = 30_000.0;
    const PASSES: usize = 15;
    let logs = resources::csic(&csic_path());
    resources::copied_logs(&logs);
    resources::reserve(4 * 1024 * 1024, "codec batch, table and timing buffers");
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    let total_bytes: usize = texts.iter().map(String::len).sum();
    println!(
        "byte_codec_speed: {} distinct texts, {} bytes, {} build",
        texts.len(),
        total_bytes,
        if cfg!(debug_assertions) {
            "DEBUG (figures mean nothing)"
        } else {
            "release"
        }
    );
    for mode in InputMode::ALL {
        let codec = codec(mode);
        let mut batch = codec.new_batch();
        let warm = encode_all(&codec, &mut batch, &texts);

        let before = allocations();
        let mut flags_seconds = Vec::with_capacity(PASSES);
        let mut input_seconds = Vec::with_capacity(PASSES);
        let after_buffers = allocations();
        for _ in 0..PASSES {
            let started = Instant::now();
            let mut truncated = 0u64;
            for text in &texts {
                truncated += u64::from(std::hint::black_box(codec.describe(text)).truncated);
            }
            flags_seconds.push(started.elapsed().as_secs_f64());
            assert_eq!(truncated, warm.truncated);

            let started = Instant::now();
            let pass = encode_all(&codec, &mut batch, &texts);
            input_seconds.push(started.elapsed().as_secs_f64());
            assert_eq!(pass, warm, "every pass gives the same batches");
        }
        assert_eq!(
            allocations() - after_buffers,
            0,
            "allocations in {PASSES} passes"
        );
        assert_eq!(after_buffers - before, 2, "the two lists of timings");

        let n = texts.len();
        let (flags_median, flags_best) = rate(n, &mut flags_seconds);
        let (input_median, input_best) = rate(n, &mut input_seconds);
        println!(
            "byte_codec_speed: mode {}: {} batches (last {} rows), truncated {} ({:.1} %), \
             empty {} ({:.1} %), mean bytes read {:.1}",
            mode.as_str(),
            warm.batches,
            warm.last_rows,
            warm.truncated,
            100.0 * warm.truncated as f64 / n as f64,
            warm.empty,
            100.0 * warm.empty as f64 / n as f64,
            warm.read_bytes as f64 / n as f64
        );
        println!(
            "byte_codec_speed: mode {}: text to flags {:.0} logs/s (best {:.0}); text to the \
             float batch {:.0} logs/s median of {PASSES} passes (best {:.0}), {:.1} us per \
             log, {:.1} times the NPU's {:.0} logs/s; {:.2} GiB/s of input written",
            mode.as_str(),
            flags_median,
            flags_best,
            input_median,
            input_best,
            1e6 / input_median,
            input_median / NPU_LOGS_PER_SECOND,
            NPU_LOGS_PER_SECOND,
            input_median * InputArch::V1.row_values() as f64 * 4.0 / (1u64 << 30) as f64
        );
        assert_eq!(warm.texts as usize, n);
        assert_eq!(warm.batches as usize, n.div_ceil(32));
        if !cfg!(debug_assertions) {
            assert!(
                input_median > NPU_LOGS_PER_SECOND,
                "the codec is slower than the NPU it feeds: {input_median:.0} logs/s"
            );
        }
    }

    // The worst case: every text fills the input, so every value is a table lookup.
    let full: Vec<String> = (0..texts.len())
        .map(|at| format!("{at:05}{}", "abcdefghij".repeat(30)))
        .collect();
    let codec = codec(InputMode::Whole);
    let mut batch = codec.new_batch();
    let warm = encode_all(&codec, &mut batch, &full);
    assert_eq!(warm.truncated as usize, full.len());
    let mut seconds = Vec::with_capacity(PASSES);
    for _ in 0..PASSES {
        let started = Instant::now();
        let pass = encode_all(&codec, &mut batch, &full);
        seconds.push(started.elapsed().as_secs_f64());
        assert_eq!(pass, warm);
    }
    let (median, best) = rate(full.len(), &mut seconds);
    println!(
        "byte_codec_speed: worst case, {} texts of 305 bytes (256 read): {median:.0} logs/s \
         median (best {best:.0}), {:.1} us per log, {:.1} times the NPU's rate",
        full.len(),
        1e6 / median,
        median / NPU_LOGS_PER_SECOND
    );
}
